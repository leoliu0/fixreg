//! Fixed-effect slopes of variables whose values are large next to their variation, of nearly collinear ones
//! (a year, its square and its cube) and of ones in other units: every result must equal that for the same
//! model in variables without these difficulties.

use fixreg_core::Ctx;
use fixreg_core::fit::{self, FactorCol, FeTerm, FitInput, FitOutput, FitSpec, Model, VcovKind, WildBootOptions};
use fixreg_core::wildboot::{Hypothesis, WildBootSpec};

const FIRMS: usize = 40;
const YEARS: usize = 30;

/// A term: factor (0 firm, 1 year, 2 group of firms, 3 firm and decade), intercept, slope variables.
type Terms = Vec<(usize, bool, Vec<usize>)>;

struct Data {
    y: Vec<f64>,
    count: Vec<f64>,
    binary: Vec<f64>,
    x: [Vec<f64>; 2],
    inst: Vec<f64>,
    w: Vec<f64>,
    factors: [Vec<f64>; 4],
    /// 0 z; 1 z + 2^20; 2 z 2^30; 3 to 5 a year u in [-1, 1], u^2, u^3; 6 to 8 the calendar year, its
    /// square and cube; 9 z and 10 z + v 2^-20 of a second variable v (11); 12 z + 2^24 or more
    slopes: Vec<Vec<f64>>,
}

fn data() -> Data {
    let mut state = 11u64;
    let mut unit = || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as f64 + 0.5) / (1u64 << 31) as f64
    };
    let mut d = Data {
        y: vec![],
        count: vec![],
        binary: vec![],
        x: [vec![], vec![]],
        inst: vec![],
        w: vec![],
        factors: std::array::from_fn(|_| vec![]),
        slopes: vec![vec![]; 13],
    };
    for t in 0..YEARS {
        for f in 0..FIRMS {
            let year = 1990.0 + t as f64;
            let u = (year - 2004.5) / 14.5;
            let mut normal = || (0..12).map(|_| unit()).sum::<f64>() - 6.0;
            let (z, v, inst) = (normal() + f as f64 / 20.0, normal(), normal());
            let common = (f % 5) as f64 * u * u + (f % 3) as f64 * u.powi(3) + (f % 4) as f64 * z / 3.0;
            let x1 = inst + normal() + 0.5 * common + 0.3 * (f % 7) as f64 * v;
            let x2 = normal() + 0.3 * z;
            d.y.push(0.2 * x1 + x2 + common + (f % 7) as f64 * v + f as f64 / 9.0 + normal());
            let index = 0.2 * x1 + 0.2 * x2 + 0.1 * common;
            d.count.push((index + 0.5 * normal()).exp());
            d.binary.push(f64::from(u8::from(unit() < 1.0 / (1.0 + (-0.5 * index).exp()))));
            d.x[0].push(x1);
            d.x[1].push(x2);
            d.inst.push(inst);
            d.w.push(0.5 + unit());
            for (c, v) in d.factors.iter_mut().zip([f, t, f % 6, f * 10 + t / 10]) {
                c.push(v as f64);
            }
            let values = [z, z + 2f64.powi(20), z * 2f64.powi(30), u, u * u, u.powi(3), year, year * year, year.powi(3), z, z + v / 2f64.powi(20), v, z + 2f64.powi(24)];
            d.slopes.iter_mut().zip(values).for_each(|(s, v)| s.push(v));
        }
    }
    d
}

fn input<'a>(d: &'a Data, terms: &Terms, y: &'a [f64], iv: bool, weights: bool) -> FitInput<'a> {
    FitInput {
        n: d.y.len(),
        y,
        x: d.x[usize::from(iv)..].iter().map(Vec::as_slice).collect(),
        endog: if iv { vec![&d.x[0]] } else { vec![] },
        inst: if iv { vec![&d.inst] } else { vec![] },
        factors: d.factors.iter().map(|f| FactorCol::F64(f)).collect(),
        factor_names: ["firm", "year", "group", "decade"].map(String::from).to_vec(),
        fe: terms.iter().map(|(f, intercept, slopes)| FeTerm { factors: vec![*f], intercept: *intercept, slopes: slopes.clone() }).collect(),
        slopes: d.slopes.iter().map(Vec::as_slice).collect(),
        weights: weights.then_some(&d.w[..]),
        offset: None,
        cluster: vec![vec![2]],
        strata: vec![],
        time: None,
        panel: None,
        lat: None,
        lon: None,
        drop: None,
    }
}

/// Pairs of terms that span the same columns: the variables without difficulties first.
fn pairs() -> Vec<(Terms, Terms)> {
    let year = |slopes: &[usize], group: usize| vec![(0, true, vec![]), (group, true, slopes.to_vec())];
    vec![
        (vec![(0, true, vec![0])], vec![(0, true, vec![1])]),
        (vec![(0, true, vec![0]), (1, true, vec![])], vec![(0, true, vec![1]), (1, true, vec![])]),
        (vec![(0, true, vec![]), (1, true, vec![0])], vec![(0, true, vec![]), (1, true, vec![1])]),
        (vec![(0, true, vec![0]), (1, true, vec![0])], vec![(0, true, vec![1]), (1, true, vec![1])]),
        // The intercepts belong to another term, of the same levels or of smaller ones.
        (vec![(0, true, vec![0])], vec![(0, true, vec![]), (0, false, vec![1])]),
        (vec![(3, true, vec![]), (0, false, vec![0])], vec![(3, true, vec![]), (0, false, vec![1])]),
        (vec![(0, true, vec![0]), (1, true, vec![])], vec![(0, true, vec![2]), (1, true, vec![])]),
        (vec![(0, true, vec![]), (1, false, vec![0])], vec![(0, true, vec![]), (1, false, vec![2])]),
        (year(&[3, 4], 2), year(&[6, 7], 2)),
        (year(&[3, 4], 2), year(&[7, 6], 2)),
        (year(&[3, 4, 5], 2), year(&[6, 7, 8], 2)),
        (year(&[3, 4, 5], 2), year(&[8, 6, 7], 2)),
        (vec![(0, true, vec![3, 4, 5])], vec![(0, true, vec![8, 7, 6])]),
        (vec![(0, true, vec![9, 11]), (1, true, vec![])], vec![(0, true, vec![9, 10]), (1, true, vec![])]),
    ]
}

/// The largest error of `fixef` plus the regressors against `eta`, relative to the largest `eta`.
fn sum_gap(d: &Data, terms: &Terms, out: &FitOutput, eta: &[f64], iv: bool) -> f64 {
    let xb = |i: usize| {
        let x = if iv { [d.x[1][i], d.x[0][i]] } else { [d.x[0][i], d.x[1][i]] };
        out.coef.iter().zip(x).map(|(b, x)| b * x).sum::<f64>()
    };
    let mut sums: Vec<f64> = out.obs.iter().map(|&i| xb(i as usize)).collect();
    for f in &out.fixef {
        let codes = &d.factors[terms[f.term].0];
        for (sum, &i) in sums.iter_mut().zip(&out.obs) {
            let i = i as usize;
            let l = f.first_obs.iter().position(|&r| codes[r as usize] == codes[i]).unwrap();
            *sum += f.values[l] * f.slope.map_or(1.0, |s| d.slopes[s][i]);
        }
    }
    let top = eta.iter().fold(0.0, |t: f64, v| t.max(v.abs()));
    sums.iter().zip(eta).map(|(s, e)| (s - e).abs() / top).fold(0.0, f64::max)
}

#[test]
fn slopes_do_not_depend_on_origin_unit_or_near_collinearity() {
    let d = data();
    let mut bad = Vec::new();
    for (good, hard) in pairs() {
        for (model, iv) in [(Model::Ols, false), (Model::Ols, true), (Model::Poisson, false), (Model::Logit, false)] {
            let y = match model {
                Model::Ols => &d.y,
                Model::Poisson => &d.count,
                Model::Logit => &d.binary,
            };
            for (vcov, weights) in [(VcovKind::Hetero, false), (VcovKind::Cluster, true), (VcovKind::Hc3, false)] {
                if vcov == VcovKind::Hc3 && (iv || model != Model::Ols) {
                    continue;
                }
                let spec = FitSpec { model, vcov, fixef_tol: 1e-12, glm_tol: 1e-12, glm_maxiter: 100, keep_resid: true, keep_fixef: true, ..FitSpec::default() };
                let run = |terms: &Terms| fit::fit(&input(&d, terms, y, iv, weights), &spec, &Ctx::quiet(2));
                let (a, b) = match (run(&good), run(&hard)) {
                    (Ok(a), Ok(b)) => (a, b),
                    (a, b) => {
                        bad.push(format!("{hard:?} {model:?} iv {iv} {vcov:?}: {:?} and {:?}", a.err(), b.err()));
                        continue;
                    }
                };
                let k = a.coef.len();
                let se = |out: &FitOutput, j: usize| out.vcov.vcov[j * k + j].sqrt();
                let coef = (0..k).map(|j| (a.coef[j] - b.coef[j]).abs() / se(&a, j)).fold(0.0, f64::max);
                let error = (0..k).map(|j| (se(&b, j) / se(&a, j) - 1.0).abs()).fold(0.0, f64::max);
                let eta = |out: &FitOutput| out.eta.clone().or_else(|| out.fitted.clone()).unwrap();
                let fitted = eta(&a).iter().zip(&eta(&b)).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                // The reported slopes and intercepts cancel where the values are large, by up to 2^20 or, for the cube, 1e9.
                let sums = if iv { 0.0 } else { sum_gap(&d, &hard, &b, &eta(&b), iv) };
                let what = format!("{hard:?} {model:?} iv {iv} {vcov:?}: b {coef:.1e}, standard errors {error:.1e}, fitted {fitted:.1e}, sum of the fixed effects {sums:.1e}");
                println!("{what}");
                if !(coef < 1e-7 && error < 1e-7 && fitted < 1e-6 && sums < 1e-5) || a.nparams != b.nparams {
                    bad.push(what);
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn wild_bootstrap_does_not_depend_on_the_slope_variables_units_or_origin() {
    let d = data();
    let mut bad = Vec::new();
    for (good, hard) in pairs() {
        for (model, iv) in [(Model::Ols, false), (Model::Ols, true), (Model::Poisson, false)] {
            for vcov in [VcovKind::Cluster, VcovKind::Hetero] {
                if model == Model::Poisson && vcov == VcovKind::Hetero {
                    continue;
                }
                let run = |terms: &Terms| {
                    let options = WildBootOptions {
                        hyp: Hypothesis::new(vec![1.0, 0.0], vec![0.0], 1, 2).unwrap(),
                        spec: WildBootSpec { reps: 99, ..WildBootSpec::default() },
                        bootcluster: None,
                    };
                    let y = if model == Model::Ols { &d.y } else { &d.count };
                    let mut input = input(&d, terms, y, iv, false);
                    if vcov == VcovKind::Hetero {
                        input.cluster.clear();
                    }
                    let spec = FitSpec { model, vcov, fixef_tol: 1e-12, glm_tol: 1e-11, glm_maxiter: 100, ..FitSpec::default() };
                    fit::wildboot(&input, &spec, &options, &Ctx::quiet(2)).unwrap().result
                };
                let (a, b) = (run(&good), run(&hard));
                let off = |a: f64, b: f64| (a - b).abs() / (1.0 + a.abs());
                let draws = a.t_boot.iter().zip(&b.t_boot).map(|(&a, &b)| off(a, b)).fold(0.0, f64::max);
                let ends = |r: &fixreg_core::wildboot::WildBootResult| r.conf_int.map_or([0.0; 2], |(lo, hi)| [lo, hi]);
                let interval = ends(&a).into_iter().zip(ends(&b)).map(|(a, b)| off(a, b)).fold(0.0, f64::max);
                let what = format!("{hard:?} {model:?} iv {iv} {vcov:?}: statistic {} and {}, p {} and {}, draws {draws:.1e}, interval {interval:.1e}", a.stat, b.stat, a.p_val, b.p_val);
                println!("{what}");
                if off(a.stat, b.stat) > 1e-6 || a.p_val != b.p_val || !(draws < 1e-5) || !(interval < 1e-5) {
                    bad.push(what);
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Slopes without intercepts of a variable with a very large mean nearly contain the constant of the other fixed
/// effects. The estimates must be right, or the model refused where rounding hides what tells them apart. (From
/// 2^43 on the variation counts as rounding of a constant.)
#[test]
fn slopes_that_rounding_hides_are_right_or_refused() {
    let mut d = data();
    // Fits with a mean of 2^24 in 70-digit arithmetic. They change by less than 1e-7 standard errors with larger ones.
    let exact = [(Model::Ols, [1.3433334493071112, 0.9895755977883949], [0.0646, 0.0955]), (Model::Poisson, [0.20887584558381986, 0.1725327009708089], [0.0097, 0.0177])];
    for (model, want, se) in exact {
        let mut refused = Vec::new();
        for power in (24..=40).step_by(2) {
            d.slopes[12] = d.slopes[0].iter().map(|z| z + 2f64.powi(power)).collect();
            let y = if model == Model::Ols { &d.y } else { &d.count };
            let run = |others: bool| {
                let mut terms: Terms = vec![(1, false, vec![12])];
                if others {
                    terms.push((0, true, vec![]));
                }
                fit::fit(&input(&d, &terms, y, false, false), &FitSpec { model, intercept: false, ..FitSpec::default() }, &Ctx::quiet(2))
            };
            // The values themselves are rounded, to multiples of 2^(power - 52).
            let allowed = 1e-7 + 2f64.powi(power - 52);
            match run(true) {
                Ok(out) => {
                    let error = (0..2).map(|j| (out.coef[j] - want[j]).abs() / se[j]).fold(0.0, f64::max);
                    println!("{model:?} 2^{power}: {error:.1e} standard errors off");
                    assert!(error < allowed, "{model:?} 2^{power}: {:?} is {error:.1e} standard errors off", out.coef);
                }
                Err(e) => {
                    let e = e.to_string();
                    println!("{model:?} 2^{power}: {e}");
                    assert!(e.contains("varies too little next to its mean"), "{model:?} 2^{power}: {e}");
                    refused.push(power);
                }
            }
            run(false).unwrap();
        }
        assert!(!refused.contains(&24), "{model:?}: refused at {refused:?}");
    }
}

/// Without intercepts, a date such as 20200220, its square and its cube contain a constant but for 1e-15 of it, which
/// is less than the rounding of the cube. What that tells is lost, and a note says so. Slopes that contain one exactly
/// (or each other) lose nothing.
#[test]
fn slopes_that_get_lost_in_rounding_are_announced() {
    let mut d = data();
    let date: Vec<f64> = (0..d.y.len()).map(|i| 20_200_000.0 + ((i / FIRMS) * 37 % 301) as f64).collect();
    let odd: Vec<f64> = (0..d.y.len()).map(|i| (i / FIRMS % 2) as f64).collect();
    let new = [
        date.iter().map(|v| v * v).collect(),
        date.iter().map(|v| v.powi(3)).collect(),
        date,
        d.factors[0].iter().map(|f| f / 7.0 + 0.1).collect(),
        odd.iter().map(|v| 1.0 - v).collect(),
        odd.iter().zip(&d.slopes[0]).map(|(o, z)| o * z / 3.0).collect(),
        odd.iter().zip(&d.slopes[0]).map(|(o, z)| (1.0 - o) * z / 3.0).collect(),
        odd,
    ];
    d.slopes.extend(new);
    let [square, cube, date, constant, even, odd_z, even_z, odd] = std::array::from_fn(|j| 13 + j);
    let cases = [
        (false, vec![date, cube, square], true),
        (true, vec![date, cube, square], true),
        (false, vec![date], false),
        (true, vec![6, 7, 8], false),
        (false, vec![constant], false),
        (true, vec![constant], false),
        (false, vec![odd, even], false),
        (false, vec![odd, even, 0], false),
        (true, vec![odd, even, 0], false),
        (false, vec![even, odd, odd_z, even_z], false),
    ];
    for (intercept, slopes, lost) in cases {
        for (model, y) in [(Model::Ols, &d.y), (Model::Poisson, &d.count), (Model::Logit, &d.binary)] {
            let terms: Terms = vec![(0, intercept, slopes.clone()), (1, true, vec![])];
            let spec = FitSpec { model, intercept: false, ..FitSpec::default() };
            let what = format!("{model:?}, intercept {intercept}, slopes {slopes:?}");
            match fit::fit(&input(&d, &terms, y, false, false), &spec, &Ctx::quiet(2)) {
                Ok(out) => assert_eq!(out.notes.iter().any(|n| n.contains("treated as collinear")), lost, "{what}: {:?}", out.notes),
                Err(e) => assert!(slopes == [date] && e.to_string().contains("varies too little next to its mean"), "{what}: {e}"),
            }
        }
    }
}
