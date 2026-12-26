//! Linear models whose regressors x and x + EPS d hardly differ and lie far from 0, and which may have
//! instruments of the same kind: coefficients, variances and tests follow from those of the same model in x
//! and d, which has no such difficulty. And a change of units changes nothing but units.

use fixreg_core::engine::{CollinearMode, EngineVce, OlsEngineOpts, OlsEngineOut, ols_fit};
use fixreg_core::fit::{self, CoefSource, FactorCol, FeTerm, FitInput, FitSpec, Flavor, VcovKind, WildBootOptions};
use fixreg_core::hac::Kernel;
use fixreg_core::wildboot::{BootMethod, Hypothesis, WildBootSpec};
use fixreg_core::{
    AbsorbTerm, AbsorberKind, Bandwidth, ConleyVce, Ctx, EstResult, FactorValues, Family, IvOptions, KernelVce, Layout, Prep, Psd, Session, Spec, TimeVars, Vce,
    WeightKind,
};

const EPS: f64 = 1e-4;

/// Columns of a model: outcome, exogenous regressors, endogenous one and instruments, if any.
#[derive(Clone)]
struct Columns {
    y: Vec<f64>,
    x: [Vec<f64>; 2],
    endog: Vec<Vec<f64>>,
    inst: Vec<Vec<f64>>,
}

struct Data {
    /// 0 unit, 1 period, 2 cluster.
    factors: [Vec<f64>; 3],
    lat: Vec<f64>,
    lon: Vec<f64>,
    w: Vec<f64>,
    columns: Columns,
}

fn data(iv: bool) -> Data {
    let mut state = 5u64;
    let mut unit = || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as f64 + 0.5) / (1u64 << 31) as f64
    };
    let empty = || Columns { y: vec![], x: [vec![], vec![]], endog: vec![], inst: vec![] };
    let mut out = Data { factors: [vec![], vec![], vec![]], lat: vec![], lon: vec![], w: vec![], columns: empty() };
    let c = &mut out.columns;
    (c.endog, c.inst) = if iv { (vec![vec![]], vec![vec![], vec![]]) } else { (vec![], vec![]) };
    for u in 0..80 {
        let (lat, lon, level) = (40.0 + 5.0 * unit(), 10.0 * unit(), unit());
        for t in 0..8 {
            for (f, v) in out.factors.iter_mut().zip([u, t, u % 17]) {
                f.push(f64::from(v));
            }
            let (x, d, shock) = (50.0 + level + unit(), 1.0 + unit() - 0.3 * level, unit() - 0.5);
            let (z1, z2) = (20.0 + unit(), 2.0 + unit());
            let endog = 0.8 * z1 - 0.5 * z2 + 0.3 * x + shock + unit();
            let c = &mut out.columns;
            c.y.push(1.5 * x - 0.7 * d + 0.4 * endog + level + (0.5 + unit()) * shock);
            c.x[0].push(x);
            c.x[1].push(d);
            if iv {
                c.endog[0].push(endog);
                c.inst[0].push(z1);
                c.inst[1].push(z2);
            }
            out.lat.push(lat);
            out.lon.push(lon);
            out.w.push(0.5 + unit());
        }
    }
    out
}

/// Nearly collinear regressors and instruments: d becomes x + EPS d, and z2 becomes z1 + EPS z2.
fn near(c: &Columns) -> Columns {
    let mix = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a + EPS * b).collect();
    let mut out = c.clone();
    out.x[1] = mix(&c.x[0], &c.x[1]);
    if let [z1, z2] = &c.inst[..] {
        out.inst[1] = mix(z1, z2);
    }
    out
}

/// The units of [endog, x1, x2, constant], without the first if there is none, that [`rescaled`] uses.
fn units(endog: usize) -> Vec<f64> {
    [1024.0, 2f64.powi(30), 1.0, 1.0][1 - endog..].to_vec()
}

/// The same in units so different that the variation of x2 besides x1 is less than 1e-13 of that of x1.
fn rescaled(c: &Columns) -> Columns {
    let mut out = c.clone();
    let of = |v: &mut Vec<f64>, unit: f64| v.iter_mut().for_each(|x| *x *= unit);
    out.endog.iter_mut().for_each(|v| of(v, units(1)[0]));
    of(&mut out.x[0], units(1)[1]);
    out.inst.iter_mut().take(1).for_each(|v| of(v, 2f64.powi(25)));
    out
}

/// Coefficients of [endog, x1, x2, constant] and variances for the regressors x, x + EPS d, in the given units,
/// from those for x, d.
fn expected(b: &[f64], v: &[f64], endog: usize, units: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let m = b.len();
    let t = |a: usize, c: usize| match (a.wrapping_sub(endog), c.wrapping_sub(endog)) {
        (0, 1) => -1.0 / EPS / units[a],
        (1, 1) => 1.0 / EPS / units[a],
        _ => f64::from(u8::from(a == c)) / units[a],
    };
    let coefs = (0..m).map(|a| (0..m).map(|c| t(a, c) * b[c]).sum()).collect();
    let var = (0..m).map(|a| (0..m * m).map(|p| t(a, p / m) * v[p] * t(a, p % m)).sum()).collect();
    (coefs, var)
}

/// Largest errors of coefficients (in standard errors) and of standard errors (relative).
fn worst(got_b: &[f64], got_v: &[f64], b: &[f64], var: &[f64]) -> (f64, f64) {
    let m = b.len();
    assert_eq!(got_b.len(), m);
    let max = |f: &dyn Fn(usize) -> f64| (0..m).map(f).fold(0.0, |a: f64, x| if x.is_nan() { f64::INFINITY } else { a.max(x) });
    (max(&|a| (got_b[a] - b[a]).abs() / var[a].sqrt()), max(&|a| ((got_v[a * m + a] / var[a]).sqrt() - 1.0).abs()))
}

fn stata(data: &Data, c: &Columns, vce: &Vce, fe: usize, weights: WeightKind) -> EstResult {
    let ctx = Ctx::quiet(2);
    let prep = Prep {
        n: c.y.len(),
        factors: data.factors.iter().map(|f| FactorValues::Num(f)).collect(),
        absorb: (0..fe).map(|f| AbsorbTerm { factors: vec![f], intercept: true, slopes: vec![], save: false }).collect(),
        slope_vars: vec![&data.lat, &data.lon],
        weights: (weights != WeightKind::None).then_some(&data.w[..]),
        weight_kind: weights,
        vce: vce.clone(),
        drop_singletons: true,
        family: Family::Gaussian,
        y_for_sep: None,
        sep_fe: false,
    };
    let mut session = Session::prepare_with(prep, &ctx, AbsorberKind::Fast).unwrap();
    let lay = Layout { nx: 2, nendog: c.endog.len(), ninst: c.inst.len() };
    let spec = Spec { tol: 1e-12, iv: IvOptions { ffirst: true, ..IvOptions::default() }, ..Spec::default() };
    let columns: Vec<&[f64]> = std::iter::once(&c.y).chain(&c.x).chain(&c.endog).chain(&c.inst).map(Vec::as_slice).collect();
    let kept: Vec<Vec<f64>> = columns.iter().map(|v| session.kept_index().iter().map(|&i| v[i as usize]).collect()).collect();
    let rows = session.gather(&kept.iter().map(Vec::as_slice).collect::<Vec<_>>(), &ctx).unwrap();
    if c.endog.is_empty() { session.ols(rows, &lay, &spec, &ctx) } else { session.iv(rows, &lay, &spec, &ctx) }.unwrap()
}

/// The library interface of native commands; `fe` = 0 with the constant or without.
fn engine(data: &Data, c: &Columns, vce: &EngineVce, fe: usize, constant: bool, weights: WeightKind, collinear: CollinearMode) -> OlsEngineOut {
    let ctx = Ctx::quiet(2);
    let prep = Prep {
        n: c.y.len(),
        factors: data.factors.iter().map(|f| FactorValues::Num(f)).collect(),
        absorb: (0..fe).map(|f| AbsorbTerm { factors: vec![f], intercept: true, slopes: vec![], save: false }).collect(),
        slope_vars: vec![],
        weights: (weights != WeightKind::None).then_some(&data.w[..]),
        weight_kind: weights,
        vce: if matches!(vce, EngineVce::Cluster { .. }) { Vce::Cluster(vec![vec![2], vec![1]]) } else { Vce::Unadjusted },
        drop_singletons: false,
        family: Family::Gaussian,
        y_for_sep: None,
        sep_fe: false,
    };
    let mut session = Session::prepare_with(prep, &ctx, AbsorberKind::Fast).unwrap();
    let rows = session.gather(&[&c.y, &c.x[0], &c.x[1]], &ctx).unwrap();
    let opts = OlsEngineOpts { vce: vce.clone(), collinear, collin_tol: 1e-13, has_constant: constant, report_constant: constant, tol: 1e-12, want_resid: true, ..OlsEngineOpts::default() };
    ols_fit(&mut session, rows, 2, &opts, &ctx).unwrap()
}

/// All that [`ols_fit`] returns about regressors x, x + EPS d, and about ones far from 0, follows from the model in
/// x and d near 0: coefficients, (X'WX)^-1, the meat, the variance, residuals and their sum of squares.
#[test]
fn engine_results_do_not_depend_on_how_the_regressors_are_written() {
    let data = data(false);
    let (time, panel): (Vec<f64>, Vec<u32>) = (data.factors[1].clone(), data.factors[0].iter().map(|&u| u as u32).collect());
    let codes: Vec<u32> = time.iter().map(|&t| t as u32).collect();
    let vces = [
        EngineVce::Ols,
        EngineVce::Robust,
        EngineVce::Hc2,
        EngineVce::Hc3,
        EngineVce::Cluster { per_subset_g_adj: false },
        EngineVce::Cluster { per_subset_g_adj: true },
        EngineVce::NeweyWest { lag: 2, time, delta: 1.0, panel: Some((panel, 80)) },
        EngineVce::DriscollKraay { lag: 2, time_codes: codes, n_periods: 8 },
    ];
    // The regressors of a model as combinations of x, d and the constant: x1 = P[0][0] x + P[1][0] d + P[2][0], ...
    let shift = 2f64.powi(20);
    let ways: [(&str, [[f64; 3]; 3], bool); 4] = [
        ("near duplicate", [[1.0, 1.0, 0.0], [0.0, EPS, 0.0], [0.0, 0.0, 1.0]], false),
        ("near duplicate in other units", [[2f64.powi(30), 1.0, 0.0], [0.0, EPS, 0.0], [0.0, 0.0, 1.0]], false),
        ("far from 0", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [shift, -shift, 1.0]], true),
        ("near duplicate far from 0", [[1.0, 1.0, 0.0], [0.0, EPS, 0.0], [64.0, 64.0, 1.0]], true),
    ];
    let mut bad = Vec::new();
    for (way, p, needs_constant) in ways {
        let mut columns = data.columns.clone();
        for j in 0..2 {
            columns.x[j] = data.columns.x[0].iter().zip(&data.columns.x[1]).map(|(x, d)| p[0][j] * x + p[1][j] * d + p[2][j]).collect();
        }
        for (fe, constant) in [(0, true), (0, false), (1, true), (1, false), (2, true)] {
            if needs_constant && !constant {
                continue;
            }
            for (weights, collinear) in [(WeightKind::None, CollinearMode::Natural), (WeightKind::None, CollinearMode::Greedy), (WeightKind::Aweight, CollinearMode::KeepAll)] {
                for vce in &vces {
                    // Not on offer with weights that are no frequencies.
                    if weights != WeightKind::None && matches!(vce, EngineVce::Hc2 | EngineVce::Hc3) {
                        continue;
                    }
                    let (good, got) = (engine(&data, &data.columns, vce, fe, constant, weights, collinear), engine(&data, &columns, vce, fe, constant, weights, collinear));
                    let m = good.msize;
                    assert_eq!((got.msize, got.rank, m), (m, 2, 2 + usize::from(constant)));
                    // With the first regressors A = X and these X P: b_P = P^-1 b, V_P = P^-1 V P^-1', M_P = P' M P.
                    let det = p[0][0] * p[1][1] - p[0][1] * p[1][0];
                    let inv = [[p[1][1] / det, -p[0][1] / det, 0.0], [-p[1][0] / det, p[0][0] / det, 0.0]];
                    let last: [f64; 3] = std::array::from_fn(|c| if c == 2 { 1.0 } else { -(p[2][0] * inv[0][c] + p[2][1] * inv[1][c]) });
                    let q = [inv[0], inv[1], last];
                    let quadratic = |t: &dyn Fn(usize, usize) -> f64, v: &[f64]| -> Vec<f64> {
                        (0..m * m).map(|ab| (0..m * m).map(|cd| t(ab / m, cd / m) * v[cd] * t(ab % m, cd % m)).sum()).collect()
                    };
                    let full = |o: &OlsEngineOut| -> Vec<f64> { o.beta.iter().copied().chain(constant.then_some(o.b0)).collect() };
                    let b: Vec<f64> = (0..m).map(|a| (0..m).map(|c| q[a][c] * full(&good)[c]).sum()).collect();
                    let v = quadratic(&|a, c| q[a][c], &good.v_unscaled);
                    let bread = quadratic(&|a, c| q[a][c], &good.bread);
                    // Errors relative to the diagonal of `size`.
                    let off_of = |got: &[f64], want: &[f64], size: &[f64]| {
                        let error = |ab: usize| (got[ab] - want[ab]).abs() / (size[ab / m * (m + 1)] * size[ab % m * (m + 1)]).sqrt();
                        (0..m * m).map(error).fold(0.0, |a: f64, x| if x.is_nan() { f64::INFINITY } else { a.max(x) })
                    };
                    let off = |got: &[f64], want: &[f64]| off_of(got, want, want);
                    let rss = good.rss / 600.0;
                    let mut errors = vec![
                        ("b", (0..m).map(|a| (full(&got)[a] - b[a]).abs() / (rss * bread[a * (m + 1)]).sqrt()).fold(0.0, f64::max)),
                        ("V", off(&got.v_unscaled, &v)),
                        ("bread", off(&got.bread, &bread)),
                        ("rss", (got.rss / good.rss - 1.0).abs()),
                        ("residuals", good.resid.as_ref().unwrap().iter().zip(got.resid.as_ref().unwrap()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)),
                    ];
                    if let (Some(a), Some(b)) = (&good.meat_raw, &got.meat_raw) {
                        // Sums of scores can be 0, so what counts is the size of the scores.
                        let scores = engine(&data, &columns, &EngineVce::Robust, fe, constant, weights, collinear).meat_raw.unwrap();
                        errors.push(("meat", off_of(b, &quadratic(&|a, c| p[c][a], a), &scores)));
                    }
                    let what = format!("{way}, {fe} fixed effects, constant {constant}, {weights:?}, {collinear:?}, {:.30}: {}", format!("{vce:?}"), errors.iter().map(|(n, e)| format!("{n} {e:.1e}")).collect::<Vec<_>>().join(", "));
                    println!("{what}");
                    if errors.iter().any(|(_, e)| *e > 1e-8) {
                        bad.push(what);
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{} of them, such as\n{}", bad.len(), bad.iter().take(12).cloned().collect::<Vec<_>>().join("\n"));
}

fn vces(iv: bool) -> Vec<Vce> {
    let time = TimeVars { time: 1, panel: Some(0), delta: 1.0 };
    let kernel = KernelVce { kernel: Kernel::Bartlett, bw: Bandwidth::Fixed(3.0), robust: true, cluster: vec![], kiefer: false, psd: Psd::None, time: time.clone() };
    let mut out = vec![Vce::Unadjusted, Vce::Robust, Vce::Cluster(vec![vec![2]]), Vce::Cluster(vec![vec![0]]), Vce::Cluster(vec![vec![0], vec![1]]), Vce::Kernel(kernel)];
    if !iv {
        out.extend([
            Vce::Hc2,
            Vce::Hc3,
            Vce::Dkraay { time, bw: Some(3) },
            Vce::Conley(ConleyVce { lat: 0, lon: 1, cutoff: Some(100.0), pixel: 0.0, spherical: false }),
        ]);
    }
    out
}

#[test]
fn stata_results_with_near_duplicates_follow_from_those_with_the_difference() {
    let mut bad = Vec::new();
    for iv in [false, true] {
        let data = data(iv);
        let (duplicates, e) = (near(&data.columns), usize::from(iv));
        for (columns, units, fe) in [(&duplicates, vec![1.0; 4], 0), (&duplicates, vec![1.0; 4], 1), (&duplicates, vec![1.0; 4], 2), (&rescaled(&duplicates), units(e), 1)] {
            for weights in [WeightKind::None, WeightKind::Pweight] {
                for vce in vces(iv) {
                    if weights == WeightKind::Pweight && matches!(vce, Vce::Unadjusted | Vce::Hc2 | Vce::Hc3) {
                        continue;
                    }
                    let (good, got) = (stata(&data, &data.columns, &vce, fe, weights), stata(&data, columns, &vce, fe, weights));
                    // What makes a two-way variance positive depends on how the regressors are written.
                    if [&good, &got].iter().any(|r| r.notes.iter().any(|n| n.contains("Cameron, Gelbach & Miller"))) {
                        continue;
                    }
                    let matrix = |r: &EstResult, name: &str| r.matrix(name).unwrap().data.clone();
                    let (b, var) = expected(&matrix(&good, "b"), &matrix(&good, "V"), e, &units);
                    let (coefs, errors) = worst(&matrix(&got, "b"), &matrix(&got, "V"), &b, &var);
                    let mut what = format!("iv {iv}, {fe} fixed effects, x1 in units of {}, {weights:?}, {vce:?}: b {coefs:.1e}, standard errors {errors:.1e}", units[e]);
                    let mut fine = coefs < 1e-7 && errors < 1e-7;
                    for name in ["F", "rss", "rmse", "j", "sargan", "widstat", "idstat", "archi2", "sstat"] {
                        if let (Some(a), Some(b)) = (good.scalar(name), got.scalar(name)) {
                            if a.is_finite() || b.is_finite() {
                                let off = ((b - a) / a).abs();
                                what += &format!(", {name} {off:.1e}");
                                fine &= off < 1e-5 || a.abs() < 1e-12 && b.abs() < 1e-8;
                            }
                        }
                    }
                    println!("{what}");
                    if !fine {
                        bad.push(what);
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

fn input<'a>(data: &'a Data, c: &'a Columns, fe: usize, cluster: bool, weights: bool) -> FitInput<'a> {
    FitInput {
        n: c.y.len(),
        y: &c.y,
        x: c.x.iter().map(Vec::as_slice).collect(),
        endog: c.endog.iter().map(Vec::as_slice).collect(),
        inst: c.inst.iter().map(Vec::as_slice).collect(),
        factors: data.factors.iter().map(|f| FactorCol::F64(f)).collect(),
        factor_names: ["unit", "period", "cluster"].map(String::from).to_vec(),
        fe: (0..fe).map(|f| FeTerm { factors: vec![f], intercept: true, slopes: vec![] }).collect(),
        slopes: vec![],
        weights: weights.then_some(&data.w[..]),
        offset: None,
        cluster: if cluster { vec![vec![2]] } else { vec![] },
        strata: vec![],
        time: Some(1),
        panel: Some(0),
        lat: Some(&data.lat),
        lon: Some(&data.lon),
        drop: None,
    }
}

#[test]
fn python_and_r_results_with_near_duplicates_follow_from_those_with_the_difference() {
    let kinds = [VcovKind::Iid, VcovKind::Hetero, VcovKind::Cluster, VcovKind::Hc3, VcovKind::DriscollKraay { lag: Some(2) }, VcovKind::NeweyWest { lag: Some(2) }];
    let mut bad = Vec::new();
    for iv in [false, true] {
        let data = data(iv);
        let (duplicates, e, same) = (near(&data.columns), usize::from(iv), vec![1.0; 4]);
        let other = rescaled(&duplicates);
        let runs = [(&duplicates, &same, 0, false), (&duplicates, &same, 0, true), (&duplicates, &same, 1, false), (&duplicates, &same, 2, false), (&duplicates, &same, 2, true)];
        for (columns, units, fe, weights) in runs.into_iter().chain([(&other, &units(e), 1, false), (&other, &units(e), 0, true)]) {
            for flavor in [Flavor::Fixest, Flavor::Pyfixest] {
                for kind in kinds {
                    if kind == VcovKind::Hc3 && iv || matches!(kind, VcovKind::DriscollKraay { .. } | VcovKind::NeweyWest { .. }) && flavor == Flavor::Pyfixest {
                        continue;
                    }
                    let spec = FitSpec { flavor, vcov: kind, fixef_tol: 1e-12, ..FitSpec::default() };
                    let run = |c: &Columns| fit::fit(&input(&data, c, fe, kind == VcovKind::Cluster, weights), &spec, &Ctx::quiet(2)).unwrap();
                    let (good, got) = (run(&data.columns), run(columns));
                    // To the order [endog, x, constant].
                    let order = |out: &fit::FitOutput| -> (Vec<f64>, Vec<f64>) {
                        let rank = |s: &CoefSource| match s {
                            CoefSource::Endog(j) => (0, *j),
                            CoefSource::X(j) => (1, *j),
                            _ => (2, 0),
                        };
                        let k = out.coef.len();
                        let mut o: Vec<usize> = (0..k).collect();
                        o.sort_by_key(|&a| rank(&out.coef_source[a]));
                        (o.iter().map(|&a| out.coef[a]).collect(), o.iter().flat_map(|&a| o.iter().map(move |&b| a * k + b)).map(|p| out.vcov.vcov[p]).collect())
                    };
                    let ((b, v), (got_b, got_v)) = (order(&good), order(&got));
                    let (b, var) = expected(&b, &v, e, units);
                    let (coefs, errors) = worst(&got_b, &got_v, &b, &var);
                    let mut what = format!("iv {iv}, {fe} fixed effects, x1 in units of {}, weights {weights}, {flavor:?}, {kind:?}: b {coefs:.1e}, standard errors {errors:.1e}", units[e]);
                    let mut fine = coefs < 1e-7 && errors < 1e-7;
                    let mut tests = vec![("F", good.stats.f_test.stat, got.stats.f_test.stat), ("ssr", good.stats.ssr, got.stats.ssr)];
                    if let (Some(a), Some(b)) = (&good.iv, &got.iv) {
                        tests.push(("Wu-Hausman", a.wu_hausman.stat, b.wu_hausman.stat));
                        tests.push(("Sargan", a.sargan.stat, b.sargan.stat));
                        tests.push(("first F", a.first_stage[0].f_test.stat, b.first_stage[0].f_test.stat));
                    }
                    for (name, a, b) in tests.into_iter().filter(|(_, a, b)| a.is_finite() || b.is_finite()) {
                        what += &format!(", {name} {:.1e}", ((b - a) / a).abs());
                        fine &= ((b - a) / a).abs() < 1e-5;
                    }
                    println!("{what}");
                    if !fine {
                        bad.push(what);
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// An instrument that is exactly uncorrelated with the endogenous regressor, as on a grid, leaves estimates that
/// rounding errors make. They come with a warning.
#[test]
fn an_instrument_without_any_correlation_brings_a_warning() {
    let mut data = data(true);
    let warned = |data: &Data| {
        let res = stata(data, &data.columns, &Vce::Robust, 0, WeightKind::None);
        res.notes.iter().any(|n| n.contains("the model is not identified"))
    };
    assert!(!warned(&data));
    let n = data.columns.y.len();
    data.columns.x = [vec![1.0; n], vec![1.0; n]];
    data.columns.endog[0] = (0..n).map(|i| 0.1 * (i / 20) as f64).collect();
    for inst in &mut data.columns.inst {
        *inst = (0..n).map(|i| 0.7 * (i % 20) as f64).collect();
    }
    assert!(warned(&data));
}

/// The statistic and the p-value of the wild bootstrap for a hypothesis that means the same in every way to
/// write the regressors: that the coefficient of d is 0.
#[test]
fn wild_bootstrap_does_not_depend_on_how_the_regressors_are_written() {
    let mut bad = Vec::new();
    for iv in [false, true] {
        let data = data(iv);
        let mut scaled = data.columns.clone();
        scaled.x[0].iter_mut().for_each(|x| *x *= 1e7);
        scaled.x[1].iter_mut().for_each(|x| *x *= 1e-3);
        scaled.inst.iter_mut().flatten().for_each(|x| *x *= 1e5);
        for fe in [0, 1] {
            for method in [BootMethod::Auto, BootMethod::Score] {
                let run = |c: &Columns| {
                    // Kept coefficients: constant, x1, x2, endogenous.
                    let k = usize::from(fe == 0) + 2 + c.endog.len();
                    let r = (0..k).map(|a| f64::from(u8::from(a == usize::from(fe == 0) + 1))).collect();
                    let options = WildBootOptions {
                        hyp: Hypothesis::new(r, vec![0.0], 1, k).unwrap(),
                        spec: WildBootSpec { reps: 199, method, conf_int: false, ..WildBootSpec::default() },
                        bootcluster: None,
                    };
                    let spec = FitSpec { vcov: VcovKind::Cluster, fixef_tol: 1e-12, ..FitSpec::default() };
                    fit::wildboot(&input(&data, c, fe, true, false), &spec, &options, &Ctx::quiet(2)).unwrap().result
                };
                let (good, duplicates, units) = (run(&data.columns), run(&near(&data.columns)), run(&scaled));
                for (name, got) in [("near duplicates", duplicates), ("other units", units)] {
                    let off = |a: &f64, b: &f64| (a - b).abs() / (1.0 + a.abs());
                    let draws = good.t_boot.iter().zip(&got.t_boot).map(|(a, b)| off(a, b)).fold(0.0, f64::max);
                    let what = format!("iv {iv}, {fe} fixed effects, {method:?}, {name}: statistic {} and {}, p {} and {}, draws {draws:.1e}", good.stat, got.stat, good.p_val, got.p_val);
                    println!("{what}");
                    if off(&good.stat, &got.stat) > 1e-6 || (good.p_val - got.p_val).abs() > 0.011 || draws > 1e-5 {
                        bad.push(what);
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
