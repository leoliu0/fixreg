//! A regressor that varies only among observations with next to no weight: in the others next to nothing is left
//! of it net of the fixed effects, and yet their part in its standard error is as large. The true values come from
//! arithmetic with 70 digits.

use fixreg_core::fit::{self, FactorCol, FeTerm, FitInput, FitSpec, Model, Ssc, VcovKind};
use fixreg_core::{AbsorbTerm, AbsorberKind, Ctx, FactorValues, Family, GlmCollinear, GlmOptions, Guess, Layout, Prep, Separation, Session, Spec, Vce, WeightKind};

/// Seven firms over twelve years, the last firm with next to no weight. `x` varies in that one only.
struct Data {
    firm: Vec<f64>,
    year: Vec<f64>,
    cluster: Vec<f64>,
    y: Vec<f64>,
    x: Vec<f64>,
    z: Vec<f64>,
    w: Option<Vec<f64>>,
}

/// `light`: outcomes (for a Poisson model) or weights (for a linear one) of the last firm; x is moved by `shift`, then scaled.
fn data(poisson: bool, light: f64, shift: f64, scale: f64) -> Data {
    let column = |f: &dyn Fn(usize, usize, usize) -> f64| (0..84).map(|i| f(i, i / 12, i % 12)).collect::<Vec<f64>>();
    let count = |i: usize, firm, year| if firm < 6 { (1 + (i * i * 3 + i * 5) % 11) as f64 } else { light * (1 + (year * 7) % 5) as f64 };
    Data {
        firm: column(&|_, firm, _| firm as f64),
        year: column(&|_, _, year| year as f64),
        cluster: column(&|_, _, year| (year / 3) as f64),
        y: if poisson { column(&count) } else { column(&|i, _, _| ((i * i * 7 + i * 3) % 23) as f64 - 9.0) },
        x: column(&|_, firm, year| ((if firm < 6 { 0.0 } else { ((year * 5) % 7) as f64 - 3.0 }) + shift) * scale),
        z: column(&|i, _, _| ((i * i * 5 + i) % 13) as f64 - 6.0),
        w: (!poisson).then(|| column(&|_, firm, year| if firm < 6 { 1.0 } else { light * (1 + year % 4) as f64 })),
    }
}

/// Coefficient and standard error of x, and the notes.
fn stata(d: &Data, vce: Vce) -> (f64, f64, Vec<String>) {
    let ctx = Ctx::quiet(2);
    let poisson = d.w.is_none();
    let term = |f| AbsorbTerm { factors: vec![f], intercept: true, slopes: vec![], save: false };
    let prep = Prep {
        n: d.y.len(),
        factors: [&d.firm, &d.year, &d.cluster].map(|f| FactorValues::Num(f)).to_vec(),
        absorb: vec![term(0), term(1)],
        slope_vars: vec![],
        weights: d.w.as_deref(),
        weight_kind: if poisson { WeightKind::None } else { WeightKind::Aweight },
        vce,
        drop_singletons: true,
        family: if poisson { Family::Poisson } else { Family::Gaussian },
        y_for_sep: poisson.then_some(&d.y[..]),
        sep_fe: poisson,
    };
    let mut session = Session::prepare_with(prep, &ctx, AbsorberKind::Fast).unwrap();
    let kept = [&d.y, &d.x, &d.z].map(|v| session.kept_index().iter().map(|&i| v[i as usize]).collect::<Vec<f64>>());
    let rows = session.gather(&kept.each_ref().map(Vec::as_slice), &ctx).unwrap();
    let (lay, spec) = (Layout { nx: 2, nendog: 0, ninst: 0 }, Spec::default());
    let res = if poisson {
        let opts = GlmOptions {
            family: Family::Poisson,
            tol: 1e-8,
            maxiter: 1000,
            itol: 1e-9,
            separation: Separation { relu: true, mu: false },
            guess: Guess::Simple,
            log: false,
            collinear: GlmCollinear::Ppmlhdfe,
        };
        session.glm(rows, &lay, None, &spec, &opts, &ctx)
    } else {
        session.ols(rows, &lay, &spec, &ctx)
    }
    .unwrap();
    (res.matrix("b").unwrap().data[0], res.matrix("V").unwrap().data[0].sqrt(), res.notes)
}

/// The same from the R and Python packages.
fn library(d: &Data, vcov: VcovKind) -> (f64, f64, Vec<String>) {
    let term = |f| FeTerm { factors: vec![f], intercept: true, slopes: vec![] };
    let input = FitInput {
        n: d.y.len(),
        y: &d.y,
        x: vec![&d.x, &d.z],
        endog: vec![],
        inst: vec![],
        factors: [&d.firm, &d.year, &d.cluster].map(|f| FactorCol::F64(f)).to_vec(),
        factor_names: ["firm", "year", "cluster"].map(String::from).to_vec(),
        fe: vec![term(0), term(1)],
        slopes: vec![],
        weights: d.w.as_deref(),
        offset: None,
        cluster: if vcov == VcovKind::Hetero { vec![] } else { vec![vec![2]] },
        strata: vec![],
        time: None,
        panel: None,
        lat: None,
        lon: None,
        drop: None,
    };
    let model = if d.w.is_none() { Model::Poisson } else { Model::Ols };
    let spec = FitSpec { model, vcov, ssc: Ssc { k_adj: false, ..Ssc::default() }, glm_maxiter: 100, ..FitSpec::default() };
    let out = fit::fit(&input, &spec, &Ctx::quiet(2)).unwrap();
    (out.coef[0], out.vcov.vcov[0].sqrt(), out.notes)
}

fn check(what: &str, (b, se, notes): (f64, f64, Vec<String>), good: [f64; 2], warned: Option<&str>) {
    assert!((b - good[0]).abs() < 2e-6 * good[1], "{what}: coefficient {b} instead of {}", good[0]);
    assert!((se / good[1] - 1.0).abs() < 5e-6, "{what}: standard error {se} instead of {}", good[1]);
    let found = notes.iter().any(|n| warned.is_some_and(|w| n.contains(w)));
    assert_eq!(found, warned.is_some(), "{what}: {notes:?}");
}

#[test]
fn poisson_standard_errors_with_tiny_means() {
    // Outcomes of the last firm; coefficient, robust and clustered standard error of x.
    let cases = [
        (1e-9, [0.057493356273922311, 0.082557118519431413, 0.082633607981302773]),
        (1e-13, [0.057493356273279651, 0.082557118524690401, 0.082633607978032528]),
    ];
    for (light, [b, robust, clustered]) in cases {
        for (shift, scale) in [(0.0, 1.0), (5.0, 1.0), (5.0, 0.1), (5.0, 1e-12)] {
            let d = data(true, light, shift, scale);
            let what = |how: &str| format!("means of {light:e}, x + {shift} times {scale:e}, {how}");
            let warned = (light < 1e-12).then_some("next to no weight");
            let good = |se: f64| [b / scale, se / scale];
            check(&what("robust"), stata(&d, Vce::Robust), good(robust), warned);
            check(&what("cluster"), stata(&d, Vce::Cluster(vec![vec![2]])), good(clustered), warned);
            if scale < 0.1 {
                // By fixest's rule such a regressor is omitted.
                continue;
            }
            check(&what("library, robust"), library(&d, VcovKind::Hetero), good(robust * (83.0f64 / 84.0).sqrt()), warned);
            check(&what("library, cluster"), library(&d, VcovKind::Cluster), good(clustered), warned);
        }
    }
}

/// Without the light firm: overdispersed outcomes and a regressor that varies in all firms.
fn ordinary(seed: u64) -> Data {
    let mut state = seed;
    let mut unit = || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as f64 + 0.5) / (1u64 << 31) as f64
    };
    let mut d = data(true, 1.0, 0.0, 1.0);
    d.x = d.z.iter().map(|z| 0.3 * z - 1.5 * unit().ln()).collect();
    d.y = d.x.iter().map(|x| ((0.5 * x).exp() * -4.0 * unit().ln() * f64::from(u8::from(unit() < 0.6))).floor()).collect();
    d
}

/// The variance is that at the estimates, not at the ones before the last step, which can still be a large one when
/// the deviance has settled: such standard errors were off by up to 1.3e-4 here.
#[test]
fn poisson_standard_errors_do_not_depend_on_the_last_step() {
    for seed in 1..=12 {
        let d = ordinary(seed);
        let (good, se, _) = stata(&d, Vce::Cluster(vec![vec![2]]));
        check(&format!("seed {seed}"), library(&d, VcovKind::Cluster), [good, se], None);
    }
}

#[test]
fn linear_models_say_when_weights_are_lost_in_rounding() {
    // With the correction for the degrees of freedom, which the R and Python packages are told to leave out above.
    let without = ((84.0f64 - 20.0) / 84.0).sqrt();
    for (light, [b, robust]) in [(1e-8, [0.0062265974145824018, 0.88980169428636935]), (1e-9, [0.0062265988761902313, 0.88980169926967356])] {
        let d = data(false, light, 5.0, 1.0);
        let warned = (light < 5e-9).then_some("get lost in rounding");
        check(&format!("weights of {light:e}"), stata(&d, Vce::Robust), [b, robust], warned);
        check(&format!("library, weights of {light:e}"), library(&d, VcovKind::Hetero), [b, robust * without], warned);
    }
}

/// Every outcome is the product of a value of its firm and one of its year: only rounding errors are left, and the
/// standard errors are 0, as in ppmlhdfe.
#[test]
fn a_perfect_fit_has_standard_errors_of_0() {
    let mut d = data(true, 1.0, 0.0, 1.0);
    d.y = (0..84).map(|i| (1 + i / 12) as f64 * (0.3 * (i % 12) as f64).exp()).collect();
    d.x = (0..84).map(|i| ((i * 5) % 7) as f64).collect();
    for vce in [Vce::Robust, Vce::Cluster(vec![vec![2]])] {
        let (b, se, notes) = stata(&d, vce);
        assert!(b.abs() < 1e-12 && se == 0.0, "coefficient {b}, standard error {se}: {notes:?}");
    }
}
