//! Integration tests for nonparametric pairs and cluster bootstrap (`fixreg-core`).
//!
//! Compares `fit::fit` and `Session` bootstrap estimation against an explicit row-duplication
//! brute-force oracle (including `idcluster`-style per-draw FE relabeling for nested FEs),
//! checks thread determinism, failure skipping, validation rejections, and `fit` vs `Session` parity.

use fixreg_core::bootstrap::ci_from_draws;
use fixreg_core::fit::{
    self, BiasMethod, BiasOptions, CoefSource, FactorCol, FeTerm, FitInput, FitSpec, Flavor, Model, VcovData, VcovKind,
    WeightsType,
};
use fixreg_core::rng::SplitMix64;
use fixreg_core::{
    AbsorbTerm, BootstrapVce, Ctx, Family, FactorValues, GlmCollinear, GlmOptions, Guess, Layout, Prep,
    Separation, Session, Spec, Vce, WeightKind,
};

#[inline]
fn next_usize(rng: &mut SplitMix64, bound: usize) -> usize {
    if bound == 1 {
        return 0;
    }
    let s = bound as u128;
    let mut x = rng.next_u64() as u128;
    let mut m = x * s;
    let mut l = m as u64;
    if l < (bound as u64) {
        let t = (bound as u64).wrapping_neg() % (bound as u64);
        while l < t {
            x = rng.next_u64() as u128;
            m = x * s;
            l = m as u64;
        }
    }
    (m >> 64) as usize
}

fn normal(rng: &mut SplitMix64) -> f64 {
    let u1 = rng.next_f64().max(1e-300);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * rng.next_f64()).cos()
}

/// Brute-force explicit row-duplication oracle over `reps` draws matching `SplitMix64::stream`.
#[allow(clippy::too_many_arguments)]
fn brute_force_row_dup(
    model: Model,
    y: &[f64],
    x: &[&[f64]],
    endog: &[&[f64]],
    inst: &[&[f64]],
    offset: Option<&[f64]>,
    weights: Option<&[f64]>,
    weights_type: WeightsType,
    intercept: bool,
    fe_cols: &[&[u32]],
    nested_fe_relabel: bool,
    cluster: Option<&[u32]>,
    strata: Option<&[u32]>,
    reps: usize,
    seed: u64,
    level: f64,
    beta_hat: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<[f64; 2]>, Vec<[f64; 2]>, Vec<[f64; 2]>, usize, Option<usize>) {
    let n = y.len();
    struct UnitRows {
        rows: Vec<usize>,
    }
    let (units, stratum_ranges, n_clust) = match (cluster, strata) {
        (None, None) => {
            let units: Vec<UnitRows> = (0..n).map(|i| UnitRows { rows: vec![i] }).collect();
            (units, vec![(0, n)], None)
        }
        (None, Some(st)) => {
            let s_max = *st.iter().max().unwrap() as usize + 1;
            let mut by_s = vec![Vec::new(); s_max];
            for (i, &s) in st.iter().enumerate() {
                by_s[s as usize].push(i);
            }
            let mut units = Vec::with_capacity(n);
            let mut ranges = Vec::with_capacity(s_max);
            for bucket in by_s {
                let start = units.len();
                for i in bucket {
                    units.push(UnitRows { rows: vec![i] });
                }
                ranges.push((start, units.len()));
            }
            (units, ranges, None)
        }
        (Some(cl), None) => {
            let g_max = *cl.iter().max().unwrap() as usize + 1;
            let mut by_g = vec![Vec::new(); g_max];
            for (i, &c) in cl.iter().enumerate() {
                by_g[c as usize].push(i);
            }
            let units: Vec<UnitRows> = by_g.into_iter().map(|rows| UnitRows { rows }).collect();
            let u = units.len();
            (units, vec![(0, u)], Some(u))
        }
        (Some(cl), Some(st)) => {
            let s_max = *st.iter().max().unwrap() as usize + 1;
            let g_max = *cl.iter().max().unwrap() as usize + 1;
            let mut by_sg: Vec<Vec<Vec<usize>>> = vec![vec![Vec::new(); g_max]; s_max];
            for i in 0..n {
                by_sg[st[i] as usize][cl[i] as usize].push(i);
            }
            let mut units = Vec::new();
            let mut ranges = Vec::with_capacity(s_max);
            for s_bucket in by_sg {
                let start = units.len();
                for rows in s_bucket {
                    if !rows.is_empty() {
                        units.push(UnitRows { rows });
                    }
                }
                ranges.push((start, units.len()));
            }
            let u = units.len();
            (units, ranges, Some(u))
        }
    };

    let want: Vec<CoefSource> = intercept
        .then_some(CoefSource::Intercept)
        .into_iter()
        .chain((0..x.len()).map(CoefSource::X))
        .chain((0..endog.len()).map(CoefSource::Endog))
        .collect();
    let k = want.len();
    let mut draws = Vec::new();
    let mut failed = 0usize;
    let ctx = Ctx::quiet(2);
    let fe_strides: Vec<usize> = fe_cols
        .iter()
        .map(|f| f.iter().copied().max().unwrap_or(0) as usize + 1)
        .collect();

    for b in 0..reps {
        let mut rng = SplitMix64::stream(seed, b as u64);
        let mut picked_units = Vec::new();
        for &(a, e) in &stratum_ranges {
            let len = e - a;
            for _ in 0..len {
                picked_units.push(a + next_usize(&mut rng, len));
            }
        }
        let mut y_b = Vec::new();
        let mut x_b = vec![Vec::new(); x.len()];
        let mut en_b = vec![Vec::new(); endog.len()];
        let mut in_b = vec![Vec::new(); inst.len()];
        let mut w_b = Vec::new();
        let mut off_b = Vec::new();
        let mut fe_b: Vec<Vec<f64>> = vec![Vec::new(); fe_cols.len()];
        for (draw_idx, &u) in picked_units.iter().enumerate() {
            for &i in &units[u].rows {
                y_b.push(y[i]);
                for (c, &src) in x.iter().enumerate() {
                    x_b[c].push(src[i]);
                }
                for (c, &src) in endog.iter().enumerate() {
                    en_b[c].push(src[i]);
                }
                for (c, &src) in inst.iter().enumerate() {
                    in_b[c].push(src[i]);
                }
                if let Some(w) = weights {
                    w_b.push(w[i]);
                }
                if let Some(o) = offset {
                    off_b.push(o[i]);
                }
                for (q, &fcol) in fe_cols.iter().enumerate() {
                    let level_code = if nested_fe_relabel {
                        (draw_idx * fe_strides[q] + fcol[i] as usize) as f64
                    } else {
                        fcol[i] as f64
                    };
                    fe_b[q].push(level_code);
                }
            }
        }
        let inp = FitInput {
            n: y_b.len(),
            y: &y_b,
            x: x_b.iter().map(Vec::as_slice).collect(),
            endog: en_b.iter().map(Vec::as_slice).collect(),
            inst: in_b.iter().map(Vec::as_slice).collect(),
            factors: fe_b.iter().map(|v| FactorCol::F64(v)).collect(),
            factor_names: (0..fe_cols.len()).map(|q| format!("f{q}")).collect(),
            fe: (0..fe_cols.len()).map(|q| FeTerm { factors: vec![q], intercept: true, slopes: Vec::new() }).collect(),
            weights: weights.map(|_| w_b.as_slice()),
            offset: offset.map(|_| off_b.as_slice()),
            ..Default::default()
        };
        let spec = FitSpec {
            model,
            intercept,
            vcov: VcovKind::Iid,
            weights_type,
            fixef_tol: 1e-12,
            glm_tol: 1e-12,
            glm_maxiter: 100,
            keep_fixef: false,
            keep_state: false,
            ..Default::default()
        };
        match fit::fit(&inp, &spec, &ctx) {
            Ok(out) if (model == Model::Ols || out.stats.converged) && want.iter().all(|s| out.coef_source.contains(s)) => {
                for s in &want {
                    let pos = out.coef_source.iter().position(|t| t == s).unwrap();
                    draws.push(out.coef[pos]);
                }
            }
            _ => failed += 1,
        }
    }

    let ok = reps - failed;
    assert!(ok >= 2, "oracle needed >=2 successful reps, got {ok}");
    let mut b_mean = vec![0.0; k];
    for row in draws.chunks_exact(k) {
        for (m, &v) in b_mean.iter_mut().zip(row) {
            *m += v;
        }
    }
    b_mean.iter_mut().for_each(|m| *m /= ok as f64);
    let mut vcov = vec![0.0; k * k];
    for row in draws.chunks_exact(k) {
        for i in 0..k {
            for j in 0..k {
                vcov[i * k + j] += (row[i] - b_mean[i]) * (row[j] - b_mean[j]);
            }
        }
    }
    vcov.iter_mut().for_each(|v| *v /= (ok - 1) as f64);
    let se: Vec<f64> = (0..k).map(|j| vcov[j * k + j].sqrt()).collect();
    let (_, ci_n, ci_p, ci_bc) = ci_from_draws(&draws, ok, beta_hat, &se, level);
    (vcov, b_mean, se, ci_n, ci_p, ci_bc, ok, n_clust)
}

fn assert_vec_close(what: &str, got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length {} != {}", got.len(), want.len());
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        let diff = (a - b).abs();
        assert!(diff <= tol * (1.0 + b.abs()), "{what}[{i}]: got {a}, want {b}, diff {diff:e}");
    }
}

fn assert_ci_close(what: &str, got: &[[f64; 2]], want: &[[f64; 2]], tol: f64) {
    assert_eq!(got.len(), want.len());
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        if b[0].is_nan() {
            assert!(a[0].is_nan() && a[1].is_nan(), "{what}[{i}]: expected NaN, got {a:?}");
        } else {
            assert_vec_close(&format!("{what}[{i}]"), a, b, tol);
        }
    }
}

struct SampleData {
    n: usize,
    y_ols: Vec<f64>,
    y_pois: Vec<f64>,
    y_logit: Vec<f64>,
    x1: Vec<f64>,
    x2: Vec<f64>,
    endog: Vec<f64>,
    z1: Vec<f64>,
    z2: Vec<f64>,
    slope: Vec<f64>,
    w_aw: Vec<f64>,
    w_fw: Vec<f64>,
    off: Vec<f64>,
    fe_nested_u: Vec<u32>,
    fe_nonnested_u: Vec<u32>,
    cl_u: Vec<u32>,
    st_u: Vec<u32>,
    fe_nested: Vec<f64>,
    fe_nonnested: Vec<f64>,
    cl: Vec<f64>,
    st: Vec<f64>,
}

fn make_data(seed: u64, n: usize) -> SampleData {
    let mut rng = SplitMix64::new(seed);
    let mut cl_u = Vec::with_capacity(n);
    let mut st_u = Vec::with_capacity(n);
    let mut fe_nested_u = Vec::with_capacity(n);
    let mut fe_nonnested_u = Vec::with_capacity(n);
    for i in 0..n {
        let c = (i % 18) as u32;
        // Clusters 0..11 lie within a single stratum; clusters 12..17 span all 3 strata.
        let s = if c < 12 { c / 4 } else { (i as u32 / 18) % 3 };
        cl_u.push(c);
        st_u.push(s);
        fe_nested_u.push(c * 2 + ((i as u32 / 18) % 2));
        fe_nonnested_u.push(((i * 5 + 1) % 7) as u32);
    }
    let mut x1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    let mut z1 = Vec::with_capacity(n);
    let mut z2 = Vec::with_capacity(n);
    let mut endog = Vec::with_capacity(n);
    let mut slope = Vec::with_capacity(n);
    let mut w_aw = Vec::with_capacity(n);
    let mut w_fw = Vec::with_capacity(n);
    let mut off = Vec::with_capacity(n);
    let mut y_ols = Vec::with_capacity(n);
    let mut y_pois = Vec::with_capacity(n);
    let mut y_logit = Vec::with_capacity(n);
    for i in 0..n {
        let v_x1 = 0.8 * normal(&mut rng) + 0.1 * ((cl_u[i] % 5) as f64);
        let v_x2 = 0.7 * normal(&mut rng) - 0.15 * (fe_nonnested_u[i] as f64);
        let v_z1 = 0.9 * normal(&mut rng);
        let v_z2 = 0.9 * normal(&mut rng);
        let u_e = normal(&mut rng);
        let v_endog = 0.6 * v_z1 - 0.4 * v_z2 + 0.3 * v_x1 + 0.5 * u_e;
        let v_slope = 0.5 + 0.3 * normal(&mut rng);
        let fe_eff = 0.15 * ((fe_nested_u[i] % 5) as f64) - 0.2 * (fe_nonnested_u[i] as f64);
        let err = normal(&mut rng);
        let yv = 0.7 + 1.2 * v_x1 - 0.6 * v_x2 + 0.9 * v_endog + fe_eff + 0.4 * u_e + 0.5 * err;
        let eta = -0.3 + 0.5 * v_x1 - 0.4 * v_x2 + 0.5 * fe_eff;
        let off_v = 0.1 * ((i % 4) as f64);
        let rate = (eta + off_v).clamp(-3.0, 2.0).exp();
        let mut p_cnt = 0.0;
        let mut prod = 1.0;
        let thresh = (-rate).exp();
        loop {
            prod *= rng.next_f64().max(1e-16);
            if prod <= thresh || p_cnt >= 25.0 {
                break;
            }
            p_cnt += 1.0;
        }
        let prob = 1.0 / (1.0 + (-eta - off_v).exp());
        let b_y = if rng.next_f64() < prob { 1.0 } else { 0.0 };

        x1.push(v_x1);
        x2.push(v_x2);
        z1.push(v_z1);
        z2.push(v_z2);
        endog.push(v_endog);
        slope.push(v_slope);
        w_aw.push(0.4 + 1.2 * rng.next_f64());
        w_fw.push(((i % 3) + 1) as f64);
        off.push(off_v);
        y_ols.push(yv);
        y_pois.push(p_cnt);
        y_logit.push(b_y);
    }

    SampleData {
        n,
        fe_nested: fe_nested_u.iter().map(|&c| c as f64).collect(),
        fe_nonnested: fe_nonnested_u.iter().map(|&c| c as f64).collect(),
        cl: cl_u.iter().map(|&c| c as f64).collect(),
        st: st_u.iter().map(|&c| c as f64).collect(),
        y_ols,
        y_pois,
        y_logit,
        x1,
        x2,
        endog,
        z1,
        z2,
        slope,
        w_aw,
        w_fw,
        off,
        fe_nested_u,
        fe_nonnested_u,
        cl_u,
        st_u,
    }
}

#[test]
fn fit_bootstrap_matches_row_duplication_oracle() {
    let d = make_data(2026, 216);
    let ctx = Ctx::quiet(2);
    let reps = 24;
    let seed = 42;
    let level = 0.90;
    let boot = VcovKind::Bootstrap { reps, seed, level };

    // Factors: 0 = fe_nested, 1 = fe_nonnested, 2 = cl, 3 = st
    let factors = vec![
        FactorCol::F64(&d.fe_nested),
        FactorCol::F64(&d.fe_nonnested),
        FactorCol::F64(&d.cl),
        FactorCol::F64(&d.st),
    ];
    let fnames = vec!["fe_n".into(), "fe_nn".into(), "cl".into(), "st".into()];

    // 1. OLS no FE (unclustered + stratified + aweights)
    {
        let inp = FitInput {
            n: d.n,
            y: &d.y_ols,
            x: vec![&d.x1, &d.x2],
            factors: factors.clone(),
            factor_names: fnames.clone(),
            weights: Some(&d.w_aw),
            strata: vec![3],
            ..Default::default()
        };
        let spec = FitSpec { vcov: boot, weights_type: WeightsType::Aweights, ..Default::default() };
        let out = fit::fit(&inp, &spec, &ctx).unwrap();
        assert!(out.vcov.df_t.is_none());
        let bs = out.vcov.bootstrap.as_ref().unwrap();
        assert_eq!(bs.n_strata, Some(3));
        assert_eq!(bs.n_clusters, None);
        let (ov, om, ose, ocn, ocp, ocb, ook, _) = brute_force_row_dup(
            Model::Ols,
            &d.y_ols,
            &[&d.x1, &d.x2],
            &[],
            &[],
            None,
            Some(&d.w_aw),
            WeightsType::Aweights,
            true,
            &[],
            false,
            None,
            Some(&d.st_u),
            reps,
            seed,
            level,
            &out.coef,
        );
        assert_eq!(bs.reps_completed, ook);
        assert_vec_close("ols nofe V", &out.vcov.vcov, &ov, 1e-10);
        assert_vec_close("ols nofe mean", &bs.b_mean, &om, 1e-10);
        assert_vec_close("ols nofe se", &bs.se, &ose, 1e-10);
        assert_ci_close("ols nofe cn", &bs.ci_normal, &ocn, 1e-10);
        assert_ci_close("ols nofe cp", &bs.ci_percentile, &ocp, 1e-10);
        assert_ci_close("ols nofe cb", &bs.ci_bc, &ocb, 1e-10);
    }

    // 2. OLS 1-way nested FE (clustered; verify idcluster-style relabeled FE oracle!)
    {
        let inp = FitInput {
            n: d.n,
            y: &d.y_ols,
            x: vec![&d.x1, &d.x2],
            factors: factors.clone(),
            factor_names: fnames.clone(),
            fe: vec![FeTerm { factors: vec![0], intercept: true, slopes: Vec::new() }],
            cluster: vec![vec![2]],
            ..Default::default()
        };
        let spec = FitSpec { vcov: boot, intercept: false, ..Default::default() };
        let out = fit::fit(&inp, &spec, &ctx).unwrap();
        let bs = out.vcov.bootstrap.as_ref().unwrap();
        assert_eq!(out.vcov.n_clusters, vec![18]);
        let (ov, om, _, _, _, _, _, _) = brute_force_row_dup(
            Model::Ols,
            &d.y_ols,
            &[&d.x1, &d.x2],
            &[],
            &[],
            None,
            None,
            WeightsType::Aweights,
            false,
            &[&d.fe_nested_u],
            true,
            Some(&d.cl_u),
            None,
            reps,
            seed,
            level,
            &out.coef,
        );
        assert_vec_close("ols nested V (idcluster oracle)", &out.vcov.vcov, &ov, 1e-10);
        assert_vec_close("ols nested mean", &bs.b_mean, &om, 1e-10);
    }

    // 3. OLS 2-way non-nested HDFE (clustered + stratified where clusters span strata -> U = 12 + 6*3 = 30)
    {
        let inp = FitInput {
            n: d.n,
            y: &d.y_ols,
            x: vec![&d.x1, &d.x2],
            factors: factors.clone(),
            factor_names: fnames.clone(),
            fe: vec![
                FeTerm { factors: vec![0], intercept: true, slopes: Vec::new() },
                FeTerm { factors: vec![1], intercept: true, slopes: Vec::new() },
            ],
            cluster: vec![vec![2]],
            strata: vec![3],
            ..Default::default()
        };
        let spec = FitSpec { vcov: boot, intercept: false, ..Default::default() };
        let out = fit::fit(&inp, &spec, &ctx).unwrap();
        let bs = out.vcov.bootstrap.as_ref().unwrap();
        assert_eq!(bs.n_strata, Some(3));
        assert_eq!(bs.n_clusters, Some(30));
        assert_eq!(out.vcov.n_clusters, vec![30]);
        let (ov, om, ose, _, ocp, ocb, _, onclust) = brute_force_row_dup(
            Model::Ols,
            &d.y_ols,
            &[&d.x1, &d.x2],
            &[],
            &[],
            None,
            None,
            WeightsType::Aweights,
            false,
            &[&d.fe_nested_u, &d.fe_nonnested_u],
            false,
            Some(&d.cl_u),
            Some(&d.st_u),
            reps,
            seed,
            level,
            &out.coef,
        );
        assert_eq!(onclust, Some(30));
        assert_vec_close("ols 2fe stratified cluster V", &out.vcov.vcov, &ov, 1e-9);
        assert_vec_close("ols 2fe mean", &bs.b_mean, &om, 1e-9);
        assert_vec_close("ols 2fe se", &bs.se, &ose, 1e-9);
        assert_ci_close("ols 2fe cp", &bs.ci_percentile, &ocp, 1e-9);
        assert_ci_close("ols 2fe cb", &bs.ci_bc, &ocb, 1e-9);
    }

    // 4. IV/2SLS (no FE unclustered, and 1-way FE clustered) including first stage
    for with_fe in [false, true] {
        let inp = FitInput {
            n: d.n,
            y: &d.y_ols,
            x: vec![&d.x1, &d.x2],
            endog: vec![&d.endog],
            inst: vec![&d.z1, &d.z2],
            factors: factors.clone(),
            factor_names: fnames.clone(),
            fe: if with_fe { vec![FeTerm { factors: vec![1], intercept: true, slopes: Vec::new() }] } else { Vec::new() },
            cluster: if with_fe { vec![vec![2]] } else { Vec::new() },
            ..Default::default()
        };
        let spec = FitSpec { vcov: boot, intercept: !with_fe, ..Default::default() };
        let out = fit::fit(&inp, &spec, &ctx).unwrap();
        let bs = out.vcov.bootstrap.as_ref().unwrap();
        let fs = &out.iv.as_ref().unwrap().first_stage[0];
        assert!(fs.vcov.bootstrap.is_some());
        assert!(fs.vcov.df_t.is_none());
        let fe_slice: Vec<&[u32]> = if with_fe { vec![&d.fe_nonnested_u] } else { Vec::new() };
        let (ov, om, _, _, _, ocb, _, _) = brute_force_row_dup(
            Model::Ols,
            &d.y_ols,
            &[&d.x1, &d.x2],
            &[&d.endog],
            &[&d.z1, &d.z2],
            None,
            None,
            WeightsType::Aweights,
            !with_fe,
            &fe_slice,
            false,
            with_fe.then_some(d.cl_u.as_slice()),
            None,
            reps,
            seed,
            level,
            &out.coef,
        );
        assert_vec_close(&format!("iv fe={with_fe} V"), &out.vcov.vcov, &ov, 1e-9);
        assert_vec_close(&format!("iv fe={with_fe} mean"), &bs.b_mean, &om, 1e-9);
        assert_ci_close(&format!("iv fe={with_fe} bc"), &bs.ci_bc, &ocb, 1e-9);
    }

    // 4b. Clustered IV fast path (nested FE + no FE) and nested varying slope OLS vs oracle refits
    {
        // Clustered IV, no FE
        let inp_iv_cl = FitInput {
            n: d.n,
            y: &d.y_ols,
            x: vec![&d.x1, &d.x2],
            endog: vec![&d.endog],
            inst: vec![&d.z1, &d.z2],
            factors: factors.clone(),
            factor_names: fnames.clone(),
            cluster: vec![vec![2]],
            ..Default::default()
        };
        let out_cl_iv = fit::fit(&inp_iv_cl, &FitSpec { vcov: boot, intercept: true, ..Default::default() }, &ctx).unwrap();
        let (ov, om, _, _, _, ocb, _, _) = brute_force_row_dup(
            Model::Ols,
            &d.y_ols,
            &[&d.x1, &d.x2],
            &[&d.endog],
            &[&d.z1, &d.z2],
            None,
            None,
            WeightsType::Aweights,
            true,
            &[],
            false,
            Some(&d.cl_u),
            None,
            reps,
            seed,
            level,
            &out_cl_iv.coef,
        );
        let bs = out_cl_iv.vcov.bootstrap.as_ref().unwrap();
        assert_vec_close("iv nofe clustered fast V", &out_cl_iv.vcov.vcov, &ov, 1e-9);
        assert_vec_close("iv nofe clustered fast mean", &bs.b_mean, &om, 1e-9);
        assert_ci_close("iv nofe clustered fast bc", &bs.ci_bc, &ocb, 1e-9);

        // Clustered IV, FE nested in cluster (`fe_nested` nested in `cl`)
        let inp_iv_n = FitInput {
            n: d.n,
            y: &d.y_ols,
            x: vec![&d.x1, &d.x2],
            endog: vec![&d.endog],
            inst: vec![&d.z1, &d.z2],
            factors: factors.clone(),
            factor_names: fnames.clone(),
            fe: vec![FeTerm { factors: vec![0], intercept: true, slopes: Vec::new() }],
            cluster: vec![vec![2]],
            ..Default::default()
        };
        let out_n_iv = fit::fit(&inp_iv_n, &FitSpec { vcov: boot, intercept: false, ..Default::default() }, &ctx).unwrap();
        let (ov, om, _, _, _, ocb, _, _) = brute_force_row_dup(
            Model::Ols,
            &d.y_ols,
            &[&d.x1, &d.x2],
            &[&d.endog],
            &[&d.z1, &d.z2],
            None,
            None,
            WeightsType::Aweights,
            false,
            &[&d.fe_nested_u],
            true,
            Some(&d.cl_u),
            None,
            reps,
            seed,
            level,
            &out_n_iv.coef,
        );
        let bs = out_n_iv.vcov.bootstrap.as_ref().unwrap();
        assert_vec_close("iv nested clustered fast V", &out_n_iv.vcov.vcov, &ov, 1e-9);
        assert_vec_close("iv nested clustered fast mean", &bs.b_mean, &om, 1e-9);
        assert_ci_close("iv nested clustered fast bc", &bs.ci_bc, &ocb, 1e-9);
    }

    // 5. Poisson (no FE and 2-way FE with offset and aweights)
    for with_fe in [false, true] {
        let inp = FitInput {
            n: d.n,
            y: &d.y_pois,
            x: vec![&d.x1, &d.x2],
            factors: factors.clone(),
            factor_names: fnames.clone(),
            fe: if with_fe {
                vec![
                    FeTerm { factors: vec![0], intercept: true, slopes: Vec::new() },
                    FeTerm { factors: vec![1], intercept: true, slopes: Vec::new() },
                ]
            } else {
                Vec::new()
            },
            weights: if with_fe { Some(&d.w_aw) } else { None },
            offset: Some(&d.off),
            cluster: if with_fe { vec![vec![2]] } else { Vec::new() },
            strata: if with_fe { vec![3] } else { Vec::new() },
            ..Default::default()
        };
        let spec = FitSpec {
            model: Model::Poisson,
            vcov: boot,
            intercept: !with_fe,
            glm_tol: 1e-12,
            glm_maxiter: 100,
            ..Default::default()
        };
        let out = fit::fit(&inp, &spec, &ctx).unwrap();
        let fe_slice: Vec<&[u32]> = if with_fe { vec![&d.fe_nested_u, &d.fe_nonnested_u] } else { Vec::new() };
        let (ov, om, _, _, _, ocb, _, _) = brute_force_row_dup(
            Model::Poisson,
            &d.y_pois,
            &[&d.x1, &d.x2],
            &[],
            &[],
            Some(&d.off),
            if with_fe { Some(&d.w_aw) } else { None },
            WeightsType::Aweights,
            !with_fe,
            &fe_slice,
            false,
            with_fe.then_some(d.cl_u.as_slice()),
            with_fe.then_some(d.st_u.as_slice()),
            reps,
            seed,
            level,
            &out.coef,
        );
        assert_vec_close(&format!("poisson fe={with_fe} V"), &out.vcov.vcov, &ov, 1e-9);
        assert_vec_close(&format!("poisson fe={with_fe} mean"), &out.vcov.bootstrap.as_ref().unwrap().b_mean, &om, 1e-9);
        assert_ci_close(&format!("poisson fe={with_fe} bc"), &out.vcov.bootstrap.as_ref().unwrap().ci_bc, &ocb, 1e-9);
    }

    // 6. Logit (no FE and 2-way FE with offset)
    for with_fe in [false, true] {
        let inp = FitInput {
            n: d.n,
            y: &d.y_logit,
            x: vec![&d.x1, &d.x2],
            factors: factors.clone(),
            factor_names: fnames.clone(),
            fe: if with_fe {
                vec![
                    FeTerm { factors: vec![0], intercept: true, slopes: Vec::new() },
                    FeTerm { factors: vec![1], intercept: true, slopes: Vec::new() },
                ]
            } else {
                Vec::new()
            },
            offset: Some(&d.off),
            cluster: if with_fe { vec![vec![2]] } else { Vec::new() },
            ..Default::default()
        };
        let spec = FitSpec {
            model: Model::Logit,
            vcov: boot,
            intercept: !with_fe,
            glm_tol: 1e-12,
            glm_maxiter: 100,
            ..Default::default()
        };
        let out = fit::fit(&inp, &spec, &ctx).unwrap();
        let fe_slice: Vec<&[u32]> = if with_fe { vec![&d.fe_nested_u, &d.fe_nonnested_u] } else { Vec::new() };
        let (ov, om, _, _, _, _, _, _) = brute_force_row_dup(
            Model::Logit,
            &d.y_logit,
            &[&d.x1, &d.x2],
            &[],
            &[],
            Some(&d.off),
            None,
            WeightsType::Aweights,
            !with_fe,
            &fe_slice,
            false,
            with_fe.then_some(d.cl_u.as_slice()),
            None,
            reps,
            seed,
            level,
            &out.coef,
        );
        assert_vec_close(&format!("logit fe={with_fe} V"), &out.vcov.vcov, &ov, 1e-8);
        assert_vec_close(&format!("logit fe={with_fe} mean"), &out.vcov.bootstrap.as_ref().unwrap().b_mean, &om, 1e-8);
    }

    // 7. Clustered fweights match explicit fweights row duplication
    {
        let inp = FitInput {
            n: d.n,
            y: &d.y_ols,
            x: vec![&d.x1, &d.x2],
            factors: factors.clone(),
            factor_names: fnames.clone(),
            fe: vec![FeTerm { factors: vec![1], intercept: true, slopes: Vec::new() }],
            weights: Some(&d.w_fw),
            cluster: vec![vec![2]],
            ..Default::default()
        };
        let spec = FitSpec {
            vcov: boot,
            intercept: false,
            flavor: Flavor::Pyfixest,
            weights_type: WeightsType::Fweights,
            ..Default::default()
        };
        let out = fit::fit(&inp, &spec, &ctx).unwrap();
        let (ov, _, _, _, _, _, _, _) = brute_force_row_dup(
            Model::Ols,
            &d.y_ols,
            &[&d.x1, &d.x2],
            &[],
            &[],
            None,
            Some(&d.w_fw),
            WeightsType::Fweights,
            false,
            &[&d.fe_nonnested_u],
            false,
            Some(&d.cl_u),
            None,
            reps,
            seed,
            level,
            &out.coef,
        );
        assert_vec_close("clustered fweight V", &out.vcov.vcov, &ov, 1e-10);
    }
}

#[test]
fn thread_determinism_and_varying_slopes() {
    let d = make_data(909, 216);
    let boot = VcovKind::Bootstrap { reps: 20, seed: 123, level: 0.95 };
    let factors = vec![
        FactorCol::F64(&d.fe_nested),
        FactorCol::F64(&d.fe_nonnested),
        FactorCol::F64(&d.cl),
    ];
    let fnames = vec!["fe_n".into(), "fe_nn".into(), "cl".into()];

    // OLS with 2 FEs + varying slope
    let inp_ols = FitInput {
        n: d.n,
        y: &d.y_ols,
        x: vec![&d.x1, &d.x2],
        factors: factors.clone(),
        factor_names: fnames.clone(),
        fe: vec![
            FeTerm { factors: vec![0], intercept: true, slopes: vec![0] },
            FeTerm { factors: vec![1], intercept: true, slopes: Vec::new() },
        ],
        slopes: vec![&d.slope],
        cluster: vec![vec![2]],
        ..Default::default()
    };
    let s_ols = FitSpec { vcov: boot, intercept: false, ..Default::default() };
    let o1 = fit::fit(&inp_ols, &s_ols, &Ctx::quiet(1)).unwrap();
    let o4 = fit::fit(&inp_ols, &s_ols, &Ctx::quiet(4)).unwrap();
    assert_eq!(o1.vcov.vcov, o4.vcov.vcov);
    assert_eq!(o1.vcov.bootstrap.as_ref().unwrap().draws, o4.vcov.bootstrap.as_ref().unwrap().draws);

    // Poisson 2-way FE, multi-threaded inner refits with reps < threads (M6d)
    let boot_small_reps = VcovKind::Bootstrap { reps: 4, seed: 123, level: 0.95 };
    let inp_p = FitInput {
        n: d.n,
        y: &d.y_pois,
        x: vec![&d.x1, &d.x2],
        factors,
        factor_names: fnames,
        fe: vec![
            FeTerm { factors: vec![0], intercept: true, slopes: Vec::new() },
            FeTerm { factors: vec![1], intercept: true, slopes: Vec::new() },
        ],
        cluster: vec![vec![2]],
        ..Default::default()
    };
    let s_p = FitSpec { model: Model::Poisson, vcov: boot, intercept: false, ..Default::default() };
    let p1 = fit::fit(&inp_p, &s_p, &Ctx::quiet(1)).unwrap();
    let p4 = fit::fit(&inp_p, &s_p, &Ctx::quiet(4)).unwrap();
    assert_eq!(p1.vcov.vcov, p4.vcov.vcov);
    assert_eq!(p1.vcov.bootstrap.as_ref().unwrap().draws, p4.vcov.bootstrap.as_ref().unwrap().draws);

    let s_p_lt = FitSpec { model: Model::Poisson, vcov: boot_small_reps, intercept: false, ..Default::default() };
    let p_t1 = fit::fit(&inp_p, &s_p_lt, &Ctx::quiet(1)).unwrap();
    let p_t8 = fit::fit(&inp_p, &s_p_lt, &Ctx::quiet(8)).unwrap();
    assert_eq!(p_t1.vcov.vcov, p_t8.vcov.vcov);
    assert_eq!(p_t1.vcov.bootstrap.as_ref().unwrap().draws, p_t8.vcov.bootstrap.as_ref().unwrap().draws);

    // Non-nested/nested varying slope fast path via fit::fit vs explicit row duplication (M6b) + reps < threads
    let d2 = make_data(910, 216);
    let inp_nslope = FitInput {
        n: d2.n,
        y: &d2.y_ols,
        x: vec![&d2.x1, &d2.x2],
        factors: vec![
            FactorCol::F64(&d2.fe_nested),
            FactorCol::F64(&d2.cl),
        ],
        factor_names: vec!["fe_n".into(), "cl".into()],
        fe: vec![FeTerm { factors: vec![0], intercept: true, slopes: vec![0] }],
        slopes: vec![&d2.slope],
        cluster: vec![vec![1]],
        ..Default::default()
    };
    let s_nslope = FitSpec { vcov: boot, intercept: false, ..Default::default() };
    let ns1 = fit::fit(&inp_nslope, &s_nslope, &Ctx::quiet(1)).unwrap();
    let ns8 = fit::fit(&inp_nslope, &s_nslope, &Ctx::quiet(8)).unwrap();
    assert_eq!(ns1.vcov.vcov, ns8.vcov.vcov);

    let g_cl = 18usize;
    let mut cl_buckets: Vec<Vec<usize>> = vec![Vec::new(); g_cl];
    for (i, &c) in d2.cl_u.iter().enumerate() {
        cl_buckets[c as usize].push(i);
    }
    let fe_stride = *d2.fe_nested_u.iter().max().unwrap() as usize + 1;
    let mut ref_draws = Vec::new();
    for b in 0..20usize {
        let mut rng_b = SplitMix64::stream(123, b as u64);
        let mut y_b = Vec::new();
        let mut x1_b = Vec::new();
        let mut x2_b = Vec::new();
        let mut sl_b = Vec::new();
        let mut fe_b = Vec::new();
        for pick_i in 0..g_cl {
            let u = next_usize(&mut rng_b, g_cl);
            for &row_i in &cl_buckets[u] {
                y_b.push(d2.y_ols[row_i]);
                x1_b.push(d2.x1[row_i]);
                x2_b.push(d2.x2[row_i]);
                sl_b.push(d2.slope[row_i]);
                fe_b.push((pick_i * fe_stride + d2.fe_nested_u[row_i] as usize) as f64);
            }
        }
        let r_inp = FitInput {
            n: y_b.len(),
            y: &y_b,
            x: vec![&x1_b, &x2_b],
            factors: vec![FactorCol::F64(&fe_b)],
            factor_names: vec!["fe_n".into()],
            fe: vec![FeTerm { factors: vec![0], intercept: true, slopes: vec![0] }],
            slopes: vec![&sl_b],
            ..Default::default()
        };
        let r_out = fit::fit(&r_inp, &FitSpec { intercept: false, ..Default::default() }, &Ctx::quiet(1)).unwrap();
        ref_draws.extend_from_slice(&r_out.coef);
    }
    let bs_ns = ns1.vcov.bootstrap.as_ref().unwrap();
    assert_eq!(bs_ns.reps_completed, 20);
    assert_vec_close("nested varying slope fast draws vs row-dup oracle", &bs_ns.draws, &ref_draws, 1e-10);
}

#[test]
fn session_vs_fit_parity() {
    let d = make_data(31415, 216);
    let ctx = Ctx::quiet(2);
    let bopts = BootstrapVce { cluster: vec![2], strata: vec![3], reps: 20, seed: 77, level: 0.95 };
    let vkind = VcovKind::Bootstrap { reps: 20, seed: 77, level: 0.95 };

    let pick = |v: &[f64], kept: &[u32]| -> Vec<f64> { kept.iter().map(|&i| v[i as usize]).collect() };

    // 1. OLS with 2-way FE + reported constant: non-constant submatrix matches fit::fit, and b_bs/V match
    {
        let prep = Prep {
            n: d.n,
            factors: vec![
                FactorValues::Num(&d.fe_nested),
                FactorValues::Num(&d.fe_nonnested),
                FactorValues::Num(&d.cl),
                FactorValues::Num(&d.st),
            ],
            absorb: vec![
                AbsorbTerm { factors: vec![0], intercept: true, slopes: Vec::new(), save: false },
                AbsorbTerm { factors: vec![1], intercept: true, slopes: Vec::new(), save: false },
            ],
            slope_vars: Vec::new(),
            weights: Some(&d.w_aw),
            weight_kind: WeightKind::Aweight,
            vce: Vce::Bootstrap(bopts.clone()),
            drop_singletons: true,
            family: Family::Gaussian,
            y_for_sep: None,
            sep_fe: false,
        };
        let mut sess = Session::prepare(prep, &ctx).unwrap();
        let kept = sess.kept_index().to_vec();
        let yk = pick(&d.y_ols, &kept);
        let x1k = pick(&d.x1, &kept);
        let x2k = pick(&d.x2, &kept);
        let rows = sess.gather(&[&yk, &x1k, &x2k], &ctx).unwrap();
        let res = sess.ols(rows, &Layout::ols(2), &Spec::default(), &ctx).unwrap();
        assert!(res.scalar("df_r").is_none_or(f64::is_nan));
        assert!(res.scalar("chi2").is_some());
        assert_eq!(res.scalar("N_clust"), Some(30.0));
        assert_eq!(res.scalar("N_strata"), Some(3.0));
        assert_eq!(res.scalar("N_reps"), Some(20.0));
        assert!(res.matrix("ci_bc").is_some());

        let inp = FitInput {
            n: d.n,
            y: &d.y_ols,
            x: vec![&d.x1, &d.x2],
            factors: vec![
                FactorCol::F64(&d.fe_nested),
                FactorCol::F64(&d.fe_nonnested),
                FactorCol::F64(&d.cl),
                FactorCol::F64(&d.st),
            ],
            factor_names: vec!["f0".into(), "f1".into(), "cl".into(), "st".into()],
            fe: vec![
                FeTerm { factors: vec![0], intercept: true, slopes: Vec::new() },
                FeTerm { factors: vec![1], intercept: true, slopes: Vec::new() },
            ],
            weights: Some(&d.w_aw),
            cluster: vec![vec![2]],
            strata: vec![3],
            ..Default::default()
        };
        let f_out = fit::fit(&inp, &FitSpec { vcov: vkind, intercept: false, ..Default::default() }, &ctx).unwrap();
        let v_ses = &res.matrix("V").unwrap().data;
        let v_2x2 = vec![v_ses[0], v_ses[1], v_ses[3], v_ses[4]];
        assert_vec_close("session ols 2x2 V vs fit", &v_2x2, &f_out.vcov.vcov, 1e-10);
        let b_bs = &res.matrix("b_bs").unwrap().data;
        assert_vec_close("session ols 2x1 b_bs vs fit", &b_bs[..2], &f_out.vcov.bootstrap.as_ref().unwrap().b_mean, 1e-10);
    }

    // 2. IV 2SLS with 1-way FE (`[endog, x]` order matches fit's `[x, endog]` permuted)
    {
        let prep = Prep {
            n: d.n,
            factors: vec![
                FactorValues::Num(&d.fe_nonnested),
                FactorValues::Num(&d.cl),
                FactorValues::Num(&d.st),
            ],
            absorb: vec![AbsorbTerm { factors: vec![0], intercept: true, slopes: Vec::new(), save: false }],
            slope_vars: Vec::new(),
            weights: None,
            weight_kind: WeightKind::None,
            vce: Vce::Bootstrap(BootstrapVce { cluster: vec![1], strata: vec![2], reps: 20, seed: 77, level: 0.95 }),
            drop_singletons: true,
            family: Family::Gaussian,
            y_for_sep: None,
            sep_fe: false,
        };
        let mut sess = Session::prepare(prep, &ctx).unwrap();
        let kept = sess.kept_index().to_vec();
        let yk = pick(&d.y_ols, &kept);
        let x1k = pick(&d.x1, &kept);
        let x2k = pick(&d.x2, &kept);
        let ek = pick(&d.endog, &kept);
        let z1k = pick(&d.z1, &kept);
        let z2k = pick(&d.z2, &kept);
        let rows = sess.gather(&[&yk, &x1k, &x2k, &ek, &z1k, &z2k], &ctx).unwrap();
        let res = sess.iv(rows, &Layout { nx: 2, nendog: 1, ninst: 2 }, &Spec::default(), &ctx).unwrap();
        assert!(res.scalar("df_r").is_none_or(f64::is_nan));
        assert!(res.scalar("chi2").is_some());
        assert!(res.scalar("F").is_none_or(f64::is_nan));
        assert_eq!(res.scalar("N_clust"), Some(30.0));

        let inp = FitInput {
            n: d.n,
            y: &d.y_ols,
            x: vec![&d.x1, &d.x2],
            endog: vec![&d.endog],
            inst: vec![&d.z1, &d.z2],
            factors: vec![
                FactorCol::F64(&d.fe_nonnested),
                FactorCol::F64(&d.cl),
                FactorCol::F64(&d.st),
            ],
            factor_names: vec!["f1".into(), "cl".into(), "st".into()],
            fe: vec![FeTerm { factors: vec![0], intercept: true, slopes: Vec::new() }],
            cluster: vec![vec![1]],
            strata: vec![2],
            ..Default::default()
        };
        let f_out = fit::fit(&inp, &FitSpec { vcov: vkind, intercept: false, ..Default::default() }, &ctx).unwrap();
        // fit order is [x1(0), x2(1), endog(2)]; session iv order is [endog(2), x1(0), x2(1)]
        let perm = [2usize, 0, 1];
        let fv = &f_out.vcov.vcov;
        let v_want: Vec<f64> = perm
            .iter()
            .flat_map(|&a| perm.iter().map(move |&b| fv[a * 3 + b]))
            .collect();
        assert_vec_close("session iv V vs fit", &res.matrix("V").unwrap().data, &v_want, 1e-10);
    }

    // 3. Poisson with 2-way FE (`sd_y` scaling + unstandardizing in glm/mod.rs!)
    {
        let prep = Prep {
            n: d.n,
            factors: vec![
                FactorValues::Num(&d.fe_nested),
                FactorValues::Num(&d.fe_nonnested),
                FactorValues::Num(&d.cl),
                FactorValues::Num(&d.st),
            ],
            absorb: vec![
                AbsorbTerm { factors: vec![0], intercept: true, slopes: Vec::new(), save: false },
                AbsorbTerm { factors: vec![1], intercept: true, slopes: Vec::new(), save: false },
            ],
            slope_vars: Vec::new(),
            weights: None,
            weight_kind: WeightKind::None,
            vce: Vce::Bootstrap(bopts.clone()),
            drop_singletons: true,
            family: Family::Poisson,
            y_for_sep: Some(&d.y_pois),
            sep_fe: true,
        };
        let mut sess = Session::prepare(prep, &ctx).unwrap();
        let kept = sess.kept_index().to_vec();
        let yk = pick(&d.y_pois, &kept);
        let x1k = pick(&d.x1, &kept);
        let x2k = pick(&d.x2, &kept);
        let off_row = sess.gather(&[&pick(&d.off, &kept)], &ctx).unwrap();
        let rows = sess.gather(&[&yk, &x1k, &x2k], &ctx).unwrap();
        let gopt = GlmOptions {
            family: Family::Poisson,
            tol: 1e-10,
            maxiter: 50,
            itol: 1e-10,
            separation: Separation::default(),
            guess: Guess::Simple,
            log: false,
            collinear: GlmCollinear::Ppmlhdfe,
        };
        let res = sess.glm(rows, &Layout::ols(2), Some(off_row), &Spec::default(), &gopt, &ctx).unwrap();

        let inp = FitInput {
            n: d.n,
            y: &d.y_pois,
            x: vec![&d.x1, &d.x2],
            factors: vec![
                FactorCol::F64(&d.fe_nested),
                FactorCol::F64(&d.fe_nonnested),
                FactorCol::F64(&d.cl),
                FactorCol::F64(&d.st),
            ],
            factor_names: vec!["f0".into(), "f1".into(), "cl".into(), "st".into()],
            fe: vec![
                FeTerm { factors: vec![0], intercept: true, slopes: Vec::new() },
                FeTerm { factors: vec![1], intercept: true, slopes: Vec::new() },
            ],
            offset: Some(&d.off),
            cluster: vec![vec![2]],
            strata: vec![3],
            ..Default::default()
        };
        let f_out = fit::fit(
            &inp,
            &FitSpec { model: Model::Poisson, vcov: vkind, intercept: false, fixef_tol: 1e-10, glm_tol: 1e-10, glm_maxiter: 50, ..Default::default() },
            &ctx,
        )
        .unwrap();
        let bs = f_out.vcov.bootstrap.as_ref().unwrap();
        assert_eq!(res.scalar("N").unwrap() as usize, f_out.nobs, "poisson N");
        assert_eq!(res.scalar("N_reps").unwrap() as usize, bs.reps_completed, "poisson N_reps");
        assert_vec_close("poisson b vs fit coef", &res.matrix("b").unwrap().data[..2], &f_out.coef, 1e-8);
        let v_ses = &res.matrix("V").unwrap().data;
        let v_2x2 = vec![v_ses[0], v_ses[1], v_ses[3], v_ses[4]];
        assert_vec_close(
            &format!("session poisson 2x2 V vs fit (b_bs={:?} vs {:?})", &res.matrix("b_bs").unwrap().data[..2], &bs.b_mean),
            &v_2x2,
            &f_out.vcov.vcov,
            1e-9,
        );
        let b_bs = &res.matrix("b_bs").unwrap().data;
        assert_vec_close("session poisson b_bs vs fit", &b_bs[..2], &f_out.vcov.bootstrap.as_ref().unwrap().b_mean, 1e-9);

        // Verify M6c: GLM _cons recovery matches explicit weighted refit draws (mean, var, bias)
        let b_hat = &res.matrix("b").unwrap().data;
        let cons_hat = b_hat[2];
        let v_ses_c = res.matrix("V").unwrap().data[8];
        let bm_c = b_bs[2];
        let mut w_draws = Vec::new();
        let st_max = 3usize;
        let mut by_sg: Vec<Vec<Vec<usize>>> = vec![vec![Vec::new(); 18]; st_max];
        for (i, (&c, &s)) in d.cl_u.iter().zip(&d.st_u).enumerate() {
            by_sg[s as usize][c as usize].push(i);
        }
        let mut unit_rows_list: Vec<Vec<usize>> = Vec::new();
        let mut s_ranges = Vec::new();
        for sb in &by_sg {
            let start = unit_rows_list.len();
            for rows_u in sb {
                if !rows_u.is_empty() {
                    unit_rows_list.push(rows_u.clone());
                }
            }
            s_ranges.push((start, unit_rows_list.len()));
        }
        for b in 0..20usize {
            let mut rng_b = SplitMix64::stream(77, b as u64);
            let mut mult = vec![0usize; unit_rows_list.len()];
            for &(sa, se) in &s_ranges {
                let len = se - sa;
                for _ in 0..len {
                    mult[sa + next_usize(&mut rng_b, len)] += 1;
                }
            }
            let mut y_w = Vec::new();
            let mut x1_w = Vec::new();
            let mut x2_w = Vec::new();
            let mut off_w = Vec::new();
            let mut w_w = Vec::new();
            let mut f0_w = Vec::new();
            let mut f1_w = Vec::new();
            for (u, &m) in mult.iter().enumerate() {
                if m == 0 {
                    continue;
                }
                for &row_i in &unit_rows_list[u] {
                    y_w.push(d.y_pois[row_i]);
                    x1_w.push(d.x1[row_i]);
                    x2_w.push(d.x2[row_i]);
                    off_w.push(d.off[row_i]);
                    w_w.push(m as f64);
                    f0_w.push(d.fe_nested[row_i]);
                    f1_w.push(d.fe_nonnested[row_i]);
                }
            }
            let r_inp = FitInput {
                n: y_w.len(),
                y: &y_w,
                x: vec![&x1_w, &x2_w],
                factors: vec![FactorCol::F64(&f0_w), FactorCol::F64(&f1_w)],
                factor_names: vec!["f0".into(), "f1".into()],
                fe: vec![
                    FeTerm { factors: vec![0], intercept: true, slopes: Vec::new() },
                    FeTerm { factors: vec![1], intercept: true, slopes: Vec::new() },
                ],
                weights: Some(&w_w),
                offset: Some(&off_w),
                ..Default::default()
            };
            let r_out = fit::fit(
                &r_inp,
                &FitSpec { model: Model::Poisson, intercept: false, fixef_tol: 1e-10, glm_tol: 1e-10, glm_maxiter: 50, keep_resid: true, keep_state: false, ..Default::default() },
                &ctx,
            )
            .unwrap();
            let eta = r_out.eta.unwrap();
            let wirls = r_out.irls_weights.unwrap();
            let mut sw = 0.0;
            let mut num = 0.0;
            for (t, &idx) in r_out.obs.iter().enumerate() {
                let ui = idx as usize;
                let wit = wirls[t];
                let xb = r_out.coef[0] * x1_w[ui] + r_out.coef[1] * x2_w[ui];
                sw += wit;
                num += wit * (eta[t] - off_w[ui] - xb);
            }
            w_draws.push(num / sw);
        }
        let ref_m = w_draws.iter().sum::<f64>() / 20.0;
        let ref_v = w_draws.iter().map(|v| (v - ref_m).powi(2)).sum::<f64>() / 19.0;
        assert_vec_close("poisson _cons b_bs", &[bm_c], &[ref_m], 1e-8);
        assert_vec_close("poisson _cons V", &[v_ses_c], &[ref_v], 1e-8);
        assert_vec_close("poisson _cons bias", &[res.matrix("bias").unwrap().data[2]], &[ref_m - cons_hat], 1e-8);
    }

    // 4. OLS no FE (including _cons) and Logit 2-way FE parity
    {
        let bopts_no_cl = BootstrapVce { cluster: Vec::new(), strata: vec![0], reps: 20, seed: 77, level: 0.95 };
        let prep = Prep {
            n: d.n,
            factors: vec![FactorValues::Num(&d.st)],
            absorb: Vec::new(),
            slope_vars: Vec::new(),
            weights: None,
            weight_kind: WeightKind::None,
            vce: Vce::Bootstrap(bopts_no_cl),
            drop_singletons: true,
            family: Family::Gaussian,
            y_for_sep: None,
            sep_fe: false,
        };
        let mut sess = Session::prepare(prep, &ctx).unwrap();
        let rows = sess.gather(&[&d.y_ols, &d.x1, &d.x2], &ctx).unwrap();
        let res = sess.ols(rows, &Layout::ols(2), &Spec::default(), &ctx).unwrap();
        let inp = FitInput {
            n: d.n,
            y: &d.y_ols,
            x: vec![&d.x1, &d.x2],
            factors: vec![FactorCol::F64(&d.st)],
            factor_names: vec!["st".into()],
            strata: vec![0],
            ..Default::default()
        };
        let f_out = fit::fit(&inp, &FitSpec { vcov: vkind, intercept: true, ..Default::default() }, &ctx).unwrap();
        // session order: [x1(1), x2(2), _cons(0)]
        let perm = [1usize, 2, 0];
        let fv = &f_out.vcov.vcov;
        let v_want: Vec<f64> = perm.iter().flat_map(|&a| perm.iter().map(move |&b| fv[a * 3 + b])).collect();
        assert_vec_close("session ols nofe V vs fit", &res.matrix("V").unwrap().data, &v_want, 1e-10);
        let fb = &f_out.vcov.bootstrap.as_ref().unwrap().b_mean;
        let b_want: Vec<f64> = perm.iter().map(|&a| fb[a]).collect();
        assert_vec_close("session ols nofe b_bs vs fit", &res.matrix("b_bs").unwrap().data, &b_want, 1e-10);
    }
    {
        let prep = Prep {
            n: d.n,
            factors: vec![
                FactorValues::Num(&d.fe_nested),
                FactorValues::Num(&d.fe_nonnested),
                FactorValues::Num(&d.cl),
                FactorValues::Num(&d.st),
            ],
            absorb: vec![
                AbsorbTerm { factors: vec![0], intercept: true, slopes: Vec::new(), save: false },
                AbsorbTerm { factors: vec![1], intercept: true, slopes: Vec::new(), save: false },
            ],
            slope_vars: Vec::new(),
            weights: None,
            weight_kind: WeightKind::None,
            vce: Vce::Bootstrap(bopts.clone()),
            drop_singletons: true,
            family: Family::Logit,
            y_for_sep: Some(&d.y_logit),
            sep_fe: true,
        };
        let mut sess = Session::prepare(prep, &ctx).unwrap();
        let kept = sess.kept_index().to_vec();
        let yk = pick(&d.y_logit, &kept);
        let x1k = pick(&d.x1, &kept);
        let x2k = pick(&d.x2, &kept);
        let off_row = sess.gather(&[&pick(&d.off, &kept)], &ctx).unwrap();
        let rows = sess.gather(&[&yk, &x1k, &x2k], &ctx).unwrap();
        let gopt = GlmOptions {
            family: Family::Logit,
            tol: 1e-10,
            maxiter: 50,
            itol: 1e-10,
            separation: Separation::default(),
            guess: Guess::Simple,
            log: false,
            collinear: GlmCollinear::Ppmlhdfe,
        };
        let res = sess.glm(rows, &Layout::ols(2), Some(off_row), &Spec::default(), &gopt, &ctx).unwrap();
        let inp = FitInput {
            n: d.n,
            y: &d.y_logit,
            x: vec![&d.x1, &d.x2],
            factors: vec![
                FactorCol::F64(&d.fe_nested),
                FactorCol::F64(&d.fe_nonnested),
                FactorCol::F64(&d.cl),
                FactorCol::F64(&d.st),
            ],
            factor_names: vec!["f0".into(), "f1".into(), "cl".into(), "st".into()],
            fe: vec![
                FeTerm { factors: vec![0], intercept: true, slopes: Vec::new() },
                FeTerm { factors: vec![1], intercept: true, slopes: Vec::new() },
            ],
            offset: Some(&d.off),
            cluster: vec![vec![2]],
            strata: vec![3],
            ..Default::default()
        };
        let f_out = fit::fit(
            &inp,
            &FitSpec { model: Model::Logit, vcov: vkind, intercept: false, fixef_tol: 1e-10, glm_tol: 1e-10, glm_maxiter: 50, ..Default::default() },
            &ctx,
        )
        .unwrap();
        let v_ses = &res.matrix("V").unwrap().data;
        let v_2x2 = vec![v_ses[0], v_ses[1], v_ses[3], v_ses[4]];
        assert_vec_close("session logit 2x2 V vs fit", &v_2x2, &f_out.vcov.vcov, 1e-8);
    }
}

#[test]
fn validation_failures_and_skips() {
    let d = make_data(555, 72);
    let ctx = Ctx::quiet(2);

    // 1. Unclustered fweights rejected in Session (code 101) and fit (InvalidInput)
    {
        let prep = Prep {
            n: d.n,
            factors: Vec::new(),
            absorb: Vec::new(),
            slope_vars: Vec::new(),
            weights: Some(&d.w_fw),
            weight_kind: WeightKind::Fweight,
            vce: Vce::Bootstrap(BootstrapVce { cluster: Vec::new(), strata: Vec::new(), reps: 10, seed: 1, level: 0.95 }),
            drop_singletons: true,
            family: Family::Gaussian,
            y_for_sep: None,
            sep_fe: false,
        };
        let mut sess = Session::prepare(prep, &ctx).unwrap();
        let rows = sess.gather(&[&d.y_ols, &d.x1], &ctx).unwrap();
        let err = sess.ols(rows, &Layout::ols(1), &Spec::default(), &ctx).unwrap_err();
        assert_eq!(err.rc(), 101, "expected r(101), got {err}");

        let inp = FitInput {
            n: d.n,
            y: &d.y_ols,
            x: vec![&d.x1],
            weights: Some(&d.w_fw),
            ..Default::default()
        };
        let spec = FitSpec {
            vcov: VcovKind::Bootstrap { reps: 10, seed: 1, level: 0.95 },
            weights_type: WeightsType::Fweights,
            ..Default::default()
        };
        let err = fit::fit(&inp, &spec, &ctx).err().unwrap();
        assert!(err.to_string().contains("frequency weights"), "{err}");
    }

    // 2. Post-hoc FitState::vcov and bias_corr reject bootstrap; invalid reps/level/multiway cluster rejected
    {
        let inp = FitInput {
            n: d.n,
            y: &d.y_logit,
            x: vec![&d.x1],
            factors: vec![FactorCol::F64(&d.fe_nested), FactorCol::F64(&d.fe_nonnested)],
            factor_names: vec!["id".into(), "yr".into()],
            fe: vec![
                FeTerm { factors: vec![0], intercept: true, slopes: Vec::new() },
                FeTerm { factors: vec![1], intercept: true, slopes: Vec::new() },
            ],
            cluster: vec![vec![0], vec![1]],
            ..Default::default()
        };
        let out = fit::fit(&inp, &FitSpec::default(), &ctx).unwrap();
        let err = out
            .state
            .as_ref()
            .unwrap()
            .vcov(
                VcovKind::Bootstrap { reps: 10, seed: 1, level: 0.95 },
                &Default::default(),
                &VcovData { factors: &inp.factors, factor_names: &inp.factor_names, ..Default::default() },
                &ctx,
            )
            .unwrap_err();
        assert!(err.to_string().contains("re-estimates the model"), "{err}");

        let bc_err = fit::bias_corr(
            &inp,
            &FitSpec { model: Model::Logit, vcov: VcovKind::Bootstrap { reps: 10, seed: 1, level: 0.95 }, intercept: false, ..Default::default() },
            &BiasOptions { method: BiasMethod::Analytical, ..Default::default() },
            &ctx,
        )
        .err()
        .unwrap();
        assert!(bc_err.to_string().contains("after bias correction"), "{bc_err}");

        // > 1 cluster dim
        let mc_err = fit::fit(
            &inp,
            &FitSpec { vcov: VcovKind::Bootstrap { reps: 10, seed: 1, level: 0.95 }, intercept: false, ..Default::default() },
            &ctx,
        )
        .err()
        .unwrap();
        assert!(mc_err.to_string().contains("at most one cluster"), "{mc_err}");

        // reps < 2 and invalid level
        assert!(fit::fit(&FitInput { cluster: Vec::new(), ..inp.clone() }, &FitSpec { vcov: VcovKind::Bootstrap { reps: 1, seed: 1, level: 0.95 }, intercept: false, ..Default::default() }, &ctx).is_err());
        assert!(fit::fit(&FitInput { cluster: Vec::new(), ..inp.clone() }, &FitSpec { vcov: VcovKind::Bootstrap { reps: 10, seed: 1, level: 1.0 }, intercept: false, ..Default::default() }, &ctx).is_err());
    }

    // 3. Skipping failed draws (sparse dummy active in only 1 of 18 clusters -> ~36% of draws lose it -> skipped, not error)
    //    and <2 completed draws fails cleanly.
    {
        let mut x_rare = vec![0.0; d.n];
        for i in 0..d.n {
            if d.cl_u[i] == 0 {
                x_rare[i] = 1.0;
            }
        }
        let inp = FitInput {
            n: d.n,
            y: &d.y_ols,
            x: vec![&d.x1, &x_rare],
            factors: vec![FactorCol::F64(&d.cl)],
            factor_names: vec!["cl".into()],
            cluster: vec![vec![0]],
            ..Default::default()
        };
        let out = fit::fit(
            &inp,
            &FitSpec { vcov: VcovKind::Bootstrap { reps: 40, seed: 7, level: 0.95 }, ..Default::default() },
            &ctx,
        )
        .unwrap();
        let bs = out.vcov.bootstrap.as_ref().unwrap();
        assert!(bs.reps_failed > 0, "expected some failed draws when rare cluster dummy vanishes");
        assert_eq!(bs.reps_completed + bs.reps_failed, 40);
        assert!(out.notes.iter().any(|n| n.contains("failed")), "{:?}", out.notes);

        // Force < 2 completed draws via Logit non-convergence (glm_maxiter = 1).
        let bad_y = vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        let bad_x = vec![-2.0, 2.0, -3.0, 3.0, -4.0, 4.0, -5.0, 5.0];
        let inp_fail = FitInput { n: 8, y: &bad_y, x: vec![&bad_x], ..Default::default() };
        let fail_err = fit::fit(
            &inp_fail,
            &FitSpec {
                model: Model::Logit,
                vcov: VcovKind::Bootstrap { reps: 5, seed: 1, level: 0.95 },
                glm_maxiter: 1,
                glm_tol: 1e-12,
                ..Default::default()
            },
            &ctx,
        )
        .err()
        .unwrap();
        assert!(fail_err.to_string().contains("insufficient successful replications"), "{fail_err}");
    }
}
