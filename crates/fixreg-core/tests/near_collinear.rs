//! Two regressors that hardly differ, x and x + EPS d: the coefficients and variances follow from those of
//! the same model in x and d, which has no such difficulty. For every variance estimator, with fixed effects
//! that take the solver many iterations.

use fixreg_core::hac::Kernel;
use fixreg_core::{
    AbsorbTerm, AbsorberKind, Bandwidth, ConleyVce, Ctx, EstResult, Family, FactorValues, GlmCollinear, GlmOptions, Guess, KernelVce, Layout, Prep, Psd, Separation,
    Session, Spec, TimeVars, Vce, WeightKind,
};

const EPS: f64 = 1e-4;

struct Data {
    /// 0 unit, 1 firm (a chain: units work in neighboring firms only), 2 period, 3 cluster.
    factors: Vec<Vec<f64>>,
    lat: Vec<f64>,
    lon: Vec<f64>,
    x: Vec<f64>,
    d: Vec<f64>,
    count: Vec<f64>,
    binary: Vec<f64>,
}

fn data() -> Data {
    let mut state = 11u64;
    let mut unit = || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as f64 + 0.5) / (1u64 << 31) as f64
    };
    let (units, periods) = (300usize, 8usize);
    let mut out = Data { factors: vec![Vec::new(); 4], lat: vec![], lon: vec![], x: vec![], d: vec![], count: vec![], binary: vec![] };
    for u in 0..units {
        let (lat, lon) = (40.0 + 5.0 * unit(), 10.0 * unit());
        for t in 0..periods {
            let firm = (u / 6 + usize::from(unit() < 0.3)) as f64;
            for (f, v) in out.factors.iter_mut().zip([u as f64, firm, t as f64, (u % 23) as f64]) {
                f.push(v);
            }
            let x = 3.0 + 2.0 * unit() + 0.05 * firm;
            let d = 0.4 * x + 2.0 * unit();
            let mean = (0.3 * x - 0.4 * d + 0.03 * firm).exp();
            out.lat.push(lat);
            out.lon.push(lon);
            out.x.push(x);
            out.d.push(d);
            out.count.push((-3.0 * mean * unit().ln()).floor());
            out.binary.push(f64::from(u8::from(unit() < mean / (1.0 + mean))));
        }
    }
    out
}

fn fit(data: &Data, second: &[f64], family: Family, vce: &Vce, fe: bool, tol: f64) -> EstResult {
    let ctx = Ctx::quiet(2);
    let y = if family == Family::Logit { &data.binary } else { &data.count };
    let absorb = if fe { vec![0, 1] } else { vec![] };
    let prep = Prep {
        n: y.len(),
        factors: data.factors.iter().map(|f| FactorValues::Num(f)).collect(),
        absorb: absorb.iter().map(|&f| AbsorbTerm { factors: vec![f], intercept: true, slopes: vec![], save: false }).collect(),
        slope_vars: vec![&data.lat, &data.lon],
        weights: None,
        weight_kind: WeightKind::None,
        vce: vce.clone(),
        drop_singletons: true,
        family,
        y_for_sep: Some(y),
        sep_fe: true,
    };
    let mut session = Session::prepare_with(prep, &ctx, AbsorberKind::Fast).unwrap();
    let pick = |v: &[f64]| -> Vec<f64> { session.kept_index().iter().map(|&i| v[i as usize]).collect() };
    let cols = [pick(y), pick(&data.x), pick(second)];
    let rows = session.gather(&cols.each_ref().map(Vec::as_slice), &ctx).unwrap();
    let opts = GlmOptions {
        family,
        tol,
        maxiter: 1000,
        itol: 0.1 * tol,
        separation: Separation { relu: family == Family::Poisson, mu: false },
        guess: Guess::Simple,
        log: false,
        collinear: GlmCollinear::Ppmlhdfe,
    };
    session.glm(rows, &Layout::ols(2), None, &Spec::default(), &opts, &ctx).unwrap()
}

#[test]
fn variances_of_near_duplicates_follow_from_those_of_the_difference() {
    let data = data();
    let duplicate: Vec<f64> = data.x.iter().zip(&data.d).map(|(x, d)| x + EPS * d).collect();
    let time = TimeVars { time: 2, panel: Some(0), delta: 1.0 };
    let kernel = |psd| Vce::Kernel(KernelVce { kernel: Kernel::Bartlett, bw: Bandwidth::Fixed(3.0), robust: true, cluster: vec![], kiefer: false, psd, time: time.clone() });
    let vces = [
        Vce::Unadjusted,
        Vce::Robust,
        Vce::Cluster(vec![vec![3]]),
        Vce::Cluster(vec![vec![0], vec![2]]),
        Vce::Hc2,
        Vce::Hc3,
        Vce::Crv3(vec![vec![3]]),
        Vce::Dkraay { time: time.clone(), bw: Some(3) },
        kernel(Psd::None),
        kernel(Psd::Zero),
        Vce::Conley(ConleyVce { lat: 0, lon: 1, cutoff: Some(100.0), pixel: 0.0, spherical: false }),
    ];
    let (mut bad, mut adjusted) = (Vec::new(), 0);
    for family in [Family::Poisson, Family::Logit] {
        for fe in [true, false] {
            for vce in &vces {
                let good = fit(&data, &data.d, family, vce, fe, 1e-12);
                let near = fit(&data, &duplicate, family, vce, fe, 1e-8);
                // What makes a two-way variance positive depends on how the regressors are written.
                if [&good, &near].iter().any(|r| r.notes.iter().any(|n| n.contains("Cameron, Gelbach & Miller"))) {
                    adjusted += 1;
                    continue;
                }
                // With d = (z - x) / EPS: b x + c d = (b - c / EPS) x + c / EPS z.
                let m = 3;
                let t = [[1.0, -1.0 / EPS, 0.0], [0.0, 1.0 / EPS, 0.0], [0.0, 0.0, 1.0]];
                let (b, v) = (&good.matrix("b").unwrap().data, &good.matrix("V").unwrap().data);
                let (got_b, got_v) = (&near.matrix("b").unwrap().data, &near.matrix("V").unwrap().data);
                let mut worst = (0.0f64, 0.0f64);
                for a in 0..m {
                    let want: f64 = (0..m).map(|c| t[a][c] * b[c]).sum();
                    let var: f64 = (0..m * m).map(|p| t[a][p / m] * v[p] * t[a][p % m]).sum();
                    worst.0 = worst.0.max((got_b[a] - want).abs() / want.abs().max(var.sqrt()));
                    worst.1 = worst.1.max(((got_v[a * m + a] / var).sqrt() - 1.0).abs());
                }
                let what = format!("{family:?}, fixed effects {fe}, {vce:?}: b {:.1e}, standard errors {:.1e}, {:?}", worst.0, worst.1, near.notes);
                println!("{what}");
                if worst.0 > 3e-6 || worst.1 > 1e-5 {
                    bad.push(what);
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    assert!(adjusted <= 2, "{adjusted} variances were adjusted");
}
