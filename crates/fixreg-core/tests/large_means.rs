//! Variables whose mean is large next to their variation (a date-time, an identifier of ten digits). Adding a
//! constant to a variable changes the constant of the model and nothing else, while a variable that the fixed
//! effects explain is omitted at every mean, also if it was stored in single precision.

use fixreg_core::fit::{self, CoefSource, FactorCol, FeTerm, FitInput, FitSpec, Flavor, Model, VcovKind, WildBootOptions};
use fixreg_core::hac::Kernel;
use fixreg_core::wildboot::{BootMethod, Hypothesis, WildBootSpec};
use fixreg_core::{
    AbsorbTerm, AbsorberKind, Bandwidth, BootstrapVce, Ctx, FactorValues, Family, GlmCollinear, GlmOptions, Guess, IvOptions, KernelVce, Layout, Prep, Psd, Separation, Session, Spec,
    TimeVars, Vce, WeightKind,
};

const FAR: f64 = (1u64 << 20) as f64;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Ols,
    Iv,
    Poisson,
    Logit,
}

const KINDS: [Kind; 4] = [Kind::Ols, Kind::Iv, Kind::Poisson, Kind::Logit];

/// Outcome, two regressors, and for instrumental variables an endogenous one and two instruments.
#[derive(Clone)]
struct Columns(Vec<Vec<f64>>);

struct Data {
    /// 0 firm, 1 place, 2 year, 3 cluster (of firms).
    factors: [Vec<f64>; 4],
    /// Effects of the levels of each factor.
    effects: [Vec<f64>; 3],
    slope: Vec<f64>,
    w: Vec<f64>,
    all: Vec<Vec<f64>>,
}

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as f64 + 0.5) / (1u64 << 31) as f64
    }
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.unit()).sum::<f64>() - 6.0
    }
}

/// Few enough binary digits that adding [`FAR`] is exact.
fn grid(v: f64) -> f64 {
    (v * 2f64.powi(20)).round() / 2f64.powi(20)
}

fn data() -> Data {
    let mut r = Rng(17);
    let levels = [120, 40, 12];
    let effects = levels.map(|g| (0..g).map(|_| grid(r.normal())).collect::<Vec<f64>>());
    let mut d = Data { factors: std::array::from_fn(|_| vec![]), effects, slope: vec![], w: vec![], all: vec![vec![]; 7] };
    for _ in 0..1500 {
        let codes = levels.map(|g| (r.unit() * f64::from(g)) as usize);
        let level: f64 = codes.iter().zip(&d.effects).map(|(&c, e)| e[c]).sum();
        for (f, v) in d.factors.iter_mut().zip([codes[0], codes[1], codes[2], codes[0] % 15]) {
            f.push(v as f64);
        }
        d.slope.push(grid(r.normal()));
        d.w.push(0.5 + r.unit());
        let (z1, z2, shock) = (grid(r.normal()), grid(r.normal()), r.normal());
        let (x1, x2) = (grid(r.normal() + 0.3 * level), grid(r.normal() - 0.2 * z1));
        let endog = grid(z1 + 0.5 * z2 + 0.4 * shock + 0.3 * x1 + r.normal());
        let index = 0.4 * x1 - 0.3 * x2 + 0.2 * level;
        let linear = grid(index + 0.5 * endog + shock);
        let count = (-3.0 * index.exp() * r.unit().ln()).floor();
        let binary = f64::from(u8::from(r.unit() < 1.0 / (1.0 + (-index).exp())));
        let values = [linear, count, binary, x1, x2, endog, z1];
        d.all.iter_mut().zip(values).for_each(|(c, v)| c.push(v));
        if d.all.len() == 7 {
            d.all.push(vec![]);
        }
        d.all[7].push(z2);
    }
    d
}

fn columns(d: &Data, kind: Kind) -> Columns {
    let pick: &[usize] = match kind {
        Kind::Ols => &[0, 3, 4],
        Kind::Iv => &[0, 3, 4, 5, 6, 7],
        Kind::Poisson => &[1, 3, 4],
        Kind::Logit => &[2, 3, 4],
    };
    Columns(pick.iter().map(|&j| d.all[j].clone()).collect())
}

/// `c` with the constants added.
fn moved(c: &Columns, by: &[f64]) -> Columns {
    Columns(c.0.iter().zip(by).map(|(v, by)| v.iter().map(|v| v + by).collect()).collect())
}

/// Terms: factor and whether it has the slope besides the intercept.
type Terms = &'static [(usize, bool)];

const TERMS: [Terms; 5] = [&[], &[(0, false)], &[(0, false), (1, false)], &[(0, false), (1, false), (2, false)], &[(1, true), (2, false)]];

/// What an estimation reports: coefficients of x1, x2, endogenous (if any), constant (if any), with those of
/// omitted variables NaN; their variance; residuals; fixed effects plus constant plus regressors.
#[derive(Debug)]
struct Got {
    b: Vec<f64>,
    v: Vec<f64>,
    omitted: Vec<bool>,
    resid: Vec<f64>,
    index: Vec<f64>,
    /// A two-way variance that was not positive was adjusted, in a way that depends on the constant of the model.
    adjusted: bool,
}

/// `parts`: with residuals and fixed effects, without which some fits keep less.
#[allow(clippy::too_many_arguments)]
fn stata(d: &Data, c: &Columns, kind: Kind, terms: Terms, vce: &Vce, weights: bool, tol: f64, parts: bool) -> Result<Got, String> {
    let ctx = Ctx::quiet(2);
    let family = match kind {
        Kind::Poisson => Family::Poisson,
        Kind::Logit => Family::Logit,
        _ => Family::Gaussian,
    };
    let glm = family != Family::Gaussian;
    let prep = Prep {
        n: d.w.len(),
        factors: d.factors.iter().map(|f| FactorValues::Num(f)).collect(),
        absorb: terms.iter().map(|&(f, s)| AbsorbTerm { factors: vec![f], intercept: true, slopes: if s { vec![0] } else { vec![] }, save: false }).collect(),
        slope_vars: vec![&d.slope],
        weights: weights.then_some(&d.w[..]),
        weight_kind: if weights { WeightKind::Pweight } else { WeightKind::None },
        vce: vce.clone(),
        drop_singletons: true,
        family,
        y_for_sep: glm.then_some(&c.0[0][..]),
        sep_fe: glm,
    };
    let mut session = Session::prepare_with(prep, &ctx, AbsorberKind::Fast).map_err(|e| e.to_string())?;
    let kept: Vec<Vec<f64>> = c.0.iter().map(|v| session.kept_index().iter().map(|&i| v[i as usize]).collect()).collect();
    let rows = session.gather(&kept.iter().map(Vec::as_slice).collect::<Vec<_>>(), &ctx).unwrap();
    let iv = kind == Kind::Iv;
    let lay = Layout { nx: 2, nendog: usize::from(iv), ninst: if iv { 2 } else { 0 } };
    let spec = Spec { tol, want_resid: parts && !glm, want_d: parts, iv: IvOptions::default(), ..Spec::default() };
    let res = match kind {
        Kind::Ols => session.ols(rows, &lay, &spec, &ctx),
        Kind::Iv => session.iv(rows, &lay, &spec, &ctx),
        _ => {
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
            session.glm(rows, &lay, None, &spec, &opts, &ctx)
        }
    }
    .map_err(|e| e.to_string())?;
    let omitted: Vec<bool> = res.status[..2 + usize::from(iv)].iter().map(|&s| s != 0).collect();
    let (b, v) = (&res.matrix("b").unwrap().data, &res.matrix("V").unwrap().data);
    // Reported: endogenous variable, x1, x2 (0 if omitted) and constant (none in a model with instruments and fixed effects).
    let (m, nx) = (b.len(), omitted.len());
    let mut cells: Vec<usize> = if iv { vec![1, 2, 0] } else { vec![0, 1] };
    cells.extend((m > nx).then_some(nx));
    let get = |p: usize, v: f64| if omitted.get(p) == Some(&true) { f64::NAN } else { v };
    let coefs: Vec<f64> = cells.iter().enumerate().map(|(p, &a)| get(p, b[a])).collect();
    let var = (0..m * m).map(|p| get(p / m, get(p % m, v[cells[p / m] * m + cells[p % m]]))).collect();
    let xb = |i: usize| (0..nx).filter(|&j| !omitted[j]).map(|j| coefs[j] * kept[1 + j][i]).sum::<f64>() + coefs.get(nx).unwrap_or(&0.0);
    let index = res.d.iter().flatten().enumerate().map(|(i, d)| d + xb(i)).collect();
    let adjusted = res.notes.iter().any(|n| n.contains("Cameron, Gelbach & Miller"));
    Ok(Got { adjusted, b: coefs, v: var, omitted, resid: res.resid.clone().unwrap_or_default(), index })
}

fn library_input<'a>(d: &'a Data, c: &'a Columns, kind: Kind, terms: Terms, weights: bool) -> FitInput<'a> {
    let iv = kind == Kind::Iv;
    FitInput {
        n: d.w.len(),
        y: &c.0[0],
        x: vec![&c.0[1], &c.0[2]],
        endog: if iv { vec![&c.0[3]] } else { vec![] },
        inst: if iv { vec![&c.0[4], &c.0[5]] } else { vec![] },
        factors: d.factors.iter().map(|f| FactorCol::F64(f)).collect(),
        factor_names: ["firm", "place", "year", "cluster"].map(String::from).to_vec(),
        fe: terms.iter().map(|&(f, s)| FeTerm { factors: vec![f], intercept: true, slopes: if s { vec![0] } else { vec![] } }).collect(),
        slopes: vec![&d.slope],
        weights: weights.then_some(&d.w[..]),
        offset: None,
        cluster: vec![vec![3]],
        strata: vec![],
        time: None,
        panel: None,
        lat: None,
        lon: None,
        drop: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn library(d: &Data, c: &Columns, kind: Kind, terms: Terms, vcov: VcovKind, flavor: Flavor, weights: bool, tol: f64) -> Result<Got, String> {
    let model = match kind {
        Kind::Poisson => Model::Poisson,
        Kind::Logit => Model::Logit,
        _ => Model::Ols,
    };
    let spec = FitSpec { model, flavor, vcov, fixef_tol: tol, glm_tol: tol, glm_maxiter: 100, keep_resid: true, ..FitSpec::default() };
    let mut input = library_input(d, c, kind, terms, weights);
    if matches!(vcov, VcovKind::Iid | VcovKind::Hetero | VcovKind::Hc3) {
        input.cluster.clear();
    }
    let out = fit::fit(&input, &spec, &Ctx::quiet(2)).map_err(|e| e.to_string())?;
    let mut names = vec![CoefSource::X(0), CoefSource::X(1)];
    if kind == Kind::Iv {
        names.push(CoefSource::Endog(0));
    }
    let omitted: Vec<bool> = names.iter().map(|n| out.collinear.contains(n)).collect();
    if terms.is_empty() {
        names.push(CoefSource::Intercept);
    }
    let cells: Vec<Option<usize>> = names.iter().map(|n| out.coef_source.iter().position(|s| s == n)).collect();
    let (k, m) = (cells.len(), out.coef.len());
    let b = cells.iter().map(|a| a.map_or(f64::NAN, |a| out.coef[a])).collect();
    let v = (0..k * k).map(|p| cells[p / k].zip(cells[p % k]).map_or(f64::NAN, |(a, b)| out.vcov.vcov[a * m + b])).collect();
    Ok(Got { adjusted: false, b, v, omitted, resid: out.resid.clone().unwrap(), index: out.eta.clone().or_else(|| out.fitted.clone()).unwrap() })
}

/// The largest difference between `got`, estimated from variables with the constants `by` added, and `good`:
/// coefficients in standard errors, standard errors (relative), residuals and the index in units of the outcome.
fn gap(good: &Got, got: &Got, by: &[f64], glm: bool) -> [f64; 4] {
    let k = good.b.len();
    let nx = good.omitted.len();
    let kept: Vec<usize> = (0..k).filter(|&j| !good.b[j].is_nan()).collect();
    let y0 = if glm { 0.0 } else { by[0] };
    // The constant that the model must have now is a combination of the old coefficients.
    let t = |a: usize, c: usize| if a == c { 1.0 } else if a == nx && c < nx { -by[1 + c] } else { 0.0 };
    let max = |v: &mut dyn Iterator<Item = f64>| v.fold(0.0, |a: f64, x| if x.is_nan() { f64::INFINITY } else { a.max(x) });
    let b = |a: usize| kept.iter().map(|&c| t(a, c) * good.b[c]).sum::<f64>() + if a == nx { y0 } else { 0.0 };
    let v = |a: usize| kept.iter().flat_map(|&c| kept.iter().map(move |&e| (c, e))).map(|(c, e)| t(a, c) * good.v[c * k + e] * t(a, e)).sum::<f64>();
    [
        max(&mut kept.iter().map(|&a| (got.b[a] - b(a)).abs() / v(a).sqrt())),
        max(&mut kept.iter().map(|&a| ((got.v[a * k + a] / v(a)).sqrt() - 1.0).abs())),
        if good.resid.len() == got.resid.len() { max(&mut good.resid.iter().zip(&got.resid).map(|(a, b)| (a - b).abs())) } else { f64::INFINITY },
        if good.index.len() == got.index.len() { max(&mut good.index.iter().zip(&got.index).map(|(a, b)| (a + y0 - b).abs())) } else { f64::INFINITY },
    ]
}

fn stata_vces(kind: Kind) -> Vec<Vce> {
    let time = TimeVars { time: 2, panel: Some(0), delta: 1.0 };
    let mut out = vec![Vce::Unadjusted, Vce::Robust, Vce::Cluster(vec![vec![3]]), Vce::Cluster(vec![vec![0], vec![2]]), Vce::Crv3(vec![vec![3]])];
    out.push(Vce::Bootstrap(BootstrapVce { cluster: vec![3], strata: vec![], reps: 25, seed: 3, level: 95.0 }));
    if kind != Kind::Iv {
        out.extend([Vce::Hc2, Vce::Hc3, Vce::Dkraay { time: time.clone(), bw: Some(3) }]);
    }
    if kind == Kind::Ols {
        out.push(Vce::Bootstrap(BootstrapVce { cluster: vec![], strata: vec![], reps: 25, seed: 3, level: 95.0 }));
    }
    out.push(Vce::Kernel(KernelVce { kernel: Kernel::Bartlett, bw: Bandwidth::Fixed(3.0), robust: true, cluster: vec![vec![0]], kiefer: false, psd: Psd::None, time }));
    out
}

/// The constants to add: to the regressors and instruments, and in linear models to the outcome.
fn shifts(kind: Kind) -> Vec<Vec<f64>> {
    match kind {
        Kind::Ols => vec![vec![0.0, FAR, 0.0], vec![FAR, 0.0, 0.0], vec![-FAR, FAR, 3.0 * FAR]],
        Kind::Iv => vec![vec![0.0, FAR, 0.0, 0.0, 0.0, 0.0], vec![0.0, 0.0, 0.0, FAR, 0.0, 0.0], vec![0.0, 0.0, 0.0, 0.0, FAR, 0.0], vec![FAR, FAR, -FAR, FAR, FAR, 2.0 * FAR]],
        _ => vec![vec![0.0, FAR, 0.0], vec![0.0, -FAR, 3.0 * FAR]],
    }
}

fn check(what: String, run: &dyn Fn(&Columns) -> Result<Got, String>, c: &Columns, kind: Kind, bad: &mut Vec<String>) {
    let good = match run(c) {
        Ok(good) => good,
        // Not on offer.
        Err(e) => return println!("{what}: {e}"),
    };
    assert!(!good.omitted.contains(&true), "{what}: {good:?}");
    for by in shifts(kind) {
        let glm = matches!(kind, Kind::Poisson | Kind::Logit);
        let (fine, line) = match run(&moved(c, &by)) {
            Ok(got) if got.omitted.contains(&true) => (false, format!("omitted {:?}", got.omitted)),
            Ok(got) => {
                let [b, se, resid, index] = gap(&good, &got, &by, glm);
                (b < 1e-6 && (se < 1e-6 || good.adjusted || got.adjusted) && resid < 1e-6 && index < 1e-5, format!("b {b:.1e}, standard errors {se:.1e}, residuals {resid:.1e}, index {index:.1e}"))
            }
            Err(e) => (false, e),
        };
        let line = format!("{what}, constants {by:?}: {line}");
        println!("{line}");
        if !fine {
            bad.push(line);
        }
    }
}

#[test]
fn a_constant_added_to_a_variable_changes_only_the_constant() {
    let d = data();
    let mut bad = Vec::new();
    for kind in KINDS {
        let c = columns(&d, kind);
        for terms in TERMS {
            for weights in [false, true] {
                for vce in stata_vces(kind) {
                    for parts in [true, false] {
                        let what = format!("Stata {kind:?} {terms:?} weights {weights} {vce:?} residuals {parts}");
                        check(what, &|c| stata(&d, c, kind, terms, &vce, weights, 1e-11, parts), &c, kind, &mut bad);
                    }
                }
                for flavor in [Flavor::Fixest, Flavor::Pyfixest] {
                    for vcov in [VcovKind::Iid, VcovKind::Hetero, VcovKind::Hc3, VcovKind::Cluster, VcovKind::Crv3, VcovKind::Bootstrap { reps: 25, seed: 3, level: 0.95 }] {
                        let what = format!("library {kind:?} {terms:?} weights {weights} {flavor:?} {vcov:?}");
                        check(what, &|c| library(&d, c, kind, terms, vcov, flavor, weights, 1e-11), &c, kind, &mut bad);
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{} of them, such as\n{}", bad.len(), bad.iter().take(30).cloned().collect::<Vec<_>>().join("\n"));
}

#[test]
fn the_wild_bootstrap_does_not_depend_on_the_means() {
    let d = data();
    let mut bad = Vec::new();
    for kind in [Kind::Ols, Kind::Iv, Kind::Poisson] {
        let c = columns(&d, kind);
        for terms in TERMS {
            for method in [BootMethod::Auto, BootMethod::Score] {
                let run = |c: &Columns| {
                    let k = 2 + usize::from(terms.is_empty()) + usize::from(kind == Kind::Iv);
                    let r = (0..k).map(|a| f64::from(u8::from(a == usize::from(terms.is_empty())))).collect();
                    let options = WildBootOptions {
                        hyp: Hypothesis::new(r, vec![0.0], 1, k).unwrap(),
                        spec: WildBootSpec { reps: 99, method, ..WildBootSpec::default() },
                        bootcluster: None,
                    };
                    let model = if kind == Kind::Poisson { Model::Poisson } else { Model::Ols };
                    let spec = FitSpec { model, vcov: VcovKind::Cluster, fixef_tol: 1e-12, glm_tol: 1e-12, glm_maxiter: 100, ..FitSpec::default() };
                    fit::wildboot(&library_input(&d, c, kind, terms, false), &spec, &options, &Ctx::quiet(2)).map(|o| o.result).map_err(|e| e.to_string())
                };
                let good = match run(&c) {
                    Ok(good) => good,
                    Err(e) => {
                        println!("{kind:?} {terms:?} {method:?}: {e}");
                        continue;
                    }
                };
                for by in shifts(kind) {
                    let what = format!("{kind:?} {terms:?} {method:?}, constants {by:?}");
                    match run(&moved(&c, &by)) {
                        Err(e) => bad.push(format!("{what}: {e}")),
                        Ok(got) => {
                            let off = |a: f64, b: f64| (a - b).abs() / (1.0 + a.abs());
                            let draws = good.t_boot.iter().zip(&got.t_boot).map(|(&a, &b)| off(a, b)).fold(0.0, f64::max);
                            let what = format!("{what}: statistic {} and {}, p {} and {}, draws {draws:.1e}", good.stat, got.stat, good.p_val, got.p_val);
                            println!("{what}");
                            if !(off(good.stat, got.stat) < 1e-6 && good.p_val == got.p_val && draws < 1e-5) {
                                bad.push(what);
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{} of them, such as\n{}", bad.len(), bad.iter().take(30).cloned().collect::<Vec<_>>().join("\n"));
}

#[test]
fn explained_variables_are_omitted_at_every_mean() {
    let d = data();
    let mut bad = Vec::new();
    for kind in KINDS {
        let c = columns(&d, kind);
        for terms in &TERMS[1..] {
            // A sum of effects of the levels, and of slopes.
            let explained: Vec<f64> = (0..d.w.len())
                .map(|i| terms.iter().map(|&(f, s)| d.effects[f][d.factors[f][i] as usize] * if s { 1.0 + 0.7 * d.slope[i] } else { 1.0 }).sum())
                .collect();
            for tol in [1e-4, 1e-8, 1e-11] {
                for weights in [false, true] {
                    for mean in [0.0, 1.0, 1e3, 1e6, 1e9] {
                        for single in [false, true] {
                            let mut c = c.clone();
                            c.0[1] = explained.iter().map(|v| v + mean).map(|v| if single { f64::from(v as f32) } else { v }).collect();
                            if single && mean == 1e9 {
                                // In steps of 64 the effects are gone, and what is left is a variable of its own.
                                continue;
                            }
                            let mut runs = vec![("Stata", stata(&d, &c, kind, terms, &Vce::Robust, weights, tol, false))];
                            for flavor in [Flavor::Fixest, Flavor::Pyfixest] {
                                runs.push(("library", library(&d, &c, kind, terms, VcovKind::Hetero, flavor, weights, tol)));
                            }
                            for (front, got) in runs {
                                let fine = got.as_ref().is_ok_and(|g| g.omitted[0] && !g.omitted[1..].contains(&true));
                                if !fine {
                                    bad.push(format!("{front} {kind:?} {terms:?} weights {weights} tolerance {tol:e} mean {mean:e} single {single}: {:?}", got.map(|g| (g.omitted, g.b))));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{} of them, such as\n{}", bad.len(), bad.iter().take(30).cloned().collect::<Vec<_>>().join("\n"));
}

/// A difference that should be 0 but for its rounding errors, as in reghdfe and ppmlhdfe. A variable in tiny units
/// stays.
#[test]
fn rounding_errors_are_omitted_and_tiny_units_are_not() {
    let d = data();
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs();
    for kind in KINDS {
        let c = columns(&d, kind);
        for terms in TERMS {
            for weights in [false, true] {
                let run = |scale: f64, every: usize| {
                    let mut c = c.clone();
                    c.0[2].iter_mut().enumerate().for_each(|(i, v)| *v *= if i % every == 0 { scale } else { 0.0 });
                    stata(&d, &c, kind, terms, &Vce::Robust, weights, 1e-10, false).unwrap()
                };
                let what = format!("{kind:?} {terms:?} weights {weights}");
                let without = run(0.0, 1);
                for scale in [1e-16, 1e-18, 1e-30] {
                    let got = run(scale, 25);
                    assert!(got.omitted[1] && !got.omitted[0], "{what} scale {scale:e}: {got:?}");
                    assert!(close(got.b[0], without.b[0]) && close(got.v[0], without.v[0]), "{what} scale {scale:e}: {got:?}, not {without:?}");
                }
                let (good, got) = (run(1.0, 1), run(1e-11, 1));
                let p = good.b.len();
                assert!(!got.omitted.contains(&true), "{what}: {got:?}");
                assert!((got.b[1] * 1e-11 - good.b[1]).abs() < 1e-7 * good.v[p + 1].sqrt(), "{what}: {got:?}, not {good:?}");
                assert!((got.v[p + 1].sqrt() * 1e-11 / good.v[p + 1].sqrt() - 1.0).abs() < 1e-6, "{what}: {got:?}, not {good:?}");
            }
        }
    }
}
