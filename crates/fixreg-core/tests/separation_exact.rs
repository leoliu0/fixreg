//! Poisson separation against exact answers: random small samples whose separated observations
//! were found by linear programming (`tests/data/gen_sep_random.py` writes `sep_random.csv`).
//!
//! One line per problem: `id;FEs;k;separated beyond the fe rule;codes...;x...;y;kept`. `kept`
//! marks the sample left once singletons, all-zero groups and separated observations are dropped
//! to a fixed point. `sep_random_more.csv` has the models of `gen_sep_more.py`, with two more
//! fields: `S` (the first FE also has slopes in the last field), `M` (more than 32 regressors),
//! `N` (no FEs) or `Z` (neither FEs nor a constant).
//! `sep_hard.csv` has the models of the same generators, out of 11,000, on which earlier versions of the
//! checks failed: 8 observations dropped without proof (611032), coefficients far off or off by 1e-4
//! because a fit had stopped too early or vanished separated observations stayed (606061, 502032,
//! 502158, 510008), or needless failures to settle the sample. From 700000 on: regressors with very
//! uneven values, polynomials, nearly or exactly collinear columns, and dummies, on which a certificate
//! search with less accurate solves dropped observations that are not separated (71xxxx, 72xxxx), missed
//! some (704009, 706018, 706031), or a fit kept coefficients from before the last drop (706111). The last
//! seven are nearly separated or nearly collinear: 7016, 7029 and 7055 came back with coefficients off by up
//! to 10 % (with y and the weights spread out, 7016, 173 and 326 have no fit that can be told in double
//! precision), and 320 and 448 failed with an error about the weights.

use fixreg_core::engine::{GlmEngineOpts, glm_fit};
use fixreg_core::fit::{self, FactorCol, FeTerm, FitInput, FitSpec, FixefRm, Flavor, Model};
use fixreg_core::{
    AbsorbTerm, AbsorberKind, Ctx, EstResult, Family, FactorValues, GlmCollinear, GlmConvention, GlmOptions, Guess, Layout, Prep, RfError, Separation, Session, Spec, Vce,
    WeightKind,
};

struct Problem {
    id: usize,
    n_lp: usize,
    codes: Vec<Vec<f64>>,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    kept: Vec<bool>,
    /// Slope variable of the first FE.
    slope: Option<Vec<f64>>,
    noconstant: bool,
    weights: Option<Vec<f64>>,
    offset: Option<Vec<f64>>,
}

/// The same problem with outcomes, weights and (every second time) exposures spread over many
/// orders of magnitude, as in trade data. The separated observations stay the same: they depend on
/// which outcomes are 0 only.
fn spread(mut p: Problem) -> Problem {
    let mut state = p.id as u64 ^ 0x9e37_79b9_7f4a_7c15;
    let mut normal = || {
        let mut unit = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as f64 + 0.5) / (1u64 << 31) as f64
        };
        (-2.0 * unit().ln()).sqrt() * (std::f64::consts::TAU * unit()).cos()
    };
    for y in &mut p.y {
        *y *= (3.0 * normal()).exp();
    }
    p.weights = Some(p.y.iter().map(|_| (2.0 * normal()).exp()).collect());
    p.offset = (p.id % 2 == 0).then(|| p.y.iter().map(|_| 2.0 * normal()).collect());
    p
}

fn problems() -> Vec<Problem> {
    let files = match std::env::var("SEP_FILE") {
        Ok(f) => vec![f],
        Err(_) => ["sep_random", "sep_random_more", "sep_hard"].map(|f| format!("{}/tests/data/{f}.csv", env!("CARGO_MANIFEST_DIR"))).to_vec(),
    };
    let text: String = files.iter().map(|f| std::fs::read_to_string(f).unwrap()).collect();
    parse(&text)
}

fn nums(s: &str) -> Vec<f64> {
    s.split(' ').map(|v| v.parse().unwrap()).collect()
}

fn parse(text: &str) -> Vec<Problem> {
    text.lines()
        .map(|l| {
            let f: Vec<&str> = l.split(';').collect();
            let (nfe, k): (usize, usize) = (f[1].parse().unwrap(), f[2].parse().unwrap());
            Problem {
                id: f[0].parse().unwrap(),
                n_lp: f[3].parse().unwrap(),
                codes: f[4..4 + nfe].iter().map(|s| nums(s)).collect(),
                x: f[4 + nfe..4 + nfe + k].iter().map(|s| nums(s)).collect(),
                y: nums(f[4 + nfe + k]),
                kept: f[5 + nfe + k].chars().map(|c| c == '1').collect(),
                slope: (f.get(6 + nfe + k) == Some(&"S")).then(|| nums(f[7 + nfe + k])),
                noconstant: f.get(6 + nfe + k) == Some(&"Z"),
                weights: None,
                offset: None,
            }
        })
        .collect()
}

/// A fit at the tightest tolerance that the data allow.
fn tight_fit(p: &Problem, on: &[usize], relu: bool, threads: usize) -> Result<(Vec<usize>, EstResult), String> {
    [1e-14, 1e-12, 1e-10, 1e-8].iter().find_map(|&tol| fit(p, on, relu, tol, threads).ok()).ok_or_else(|| "no fit at any tolerance".into())
}

/// The ways through the code that settle separation.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Path {
    /// The default: the Newton fit judges its own steps.
    Newton,
    /// A solver that does not judge its steps (as with many regressors or levels, or slopes).
    Irls,
    /// `separation(fe relu mu)`: the `mu` rule has nothing left to drop.
    Mu,
    /// The fixest conventions with the `relu` check: settled before the main fit. (Python's `ir` check
    /// has its own test below; R and Python run no other check by default, as fixest.)
    Fixest,
    /// The check alone (`tagsep()`).
    Alone,
}

/// The accuracy of the coefficients, relative to the larger of the coefficient and its standard error,
/// that a fit with nearly collinear regressors states in its warning.
fn stated_accuracy(res: &EstResult) -> Option<f64> {
    let note = res.notes.iter().find(|n| n.contains("the coefficients are accurate only"))?;
    let (_, rest) = note.split_once("only to about ").unwrap();
    Some(rest.split_once(" times").unwrap().0.parse().unwrap())
}

/// The same for the standard errors, relative to them.
fn stated_se_accuracy(res: &EstResult) -> Option<f64> {
    let after = ["standard errors are accurate only to about ", "and are accurate only to about ", "the standard errors to about "];
    res.notes.iter().find_map(|n| {
        let (_, rest) = after.iter().find_map(|a| n.split_once(a))?;
        Some(rest.split_once(" times").unwrap().0.parse().unwrap())
    })
}

/// Coefficients and standard errors.
fn estimates(res: &EstResult) -> (Vec<f64>, Vec<f64>) {
    let (b, v) = (&res.matrix("b").unwrap().data, &res.matrix("V").unwrap().data);
    (b.clone(), (0..b.len()).map(|j| v[j * (b.len() + 1)].sqrt()).collect())
}

const NOT_CONVERGED: &str = "reported as not converged";

/// Kept rows (input numbering) and estimates of a fit on the rows `on`.
fn fit(p: &Problem, on: &[usize], relu: bool, tol: f64, threads: usize) -> Result<(Vec<usize>, EstResult), String> {
    let (kept, res, _) = fit_by(Path::Newton, p, on, relu, tol, threads)?;
    Ok((kept, res.unwrap()))
}

/// The same on any path, and whether the check is sure of the sample. If it is not, and rightly so, that is an error.
fn fit_by(path: Path, p: &Problem, on: &[usize], relu: bool, tol: f64, threads: usize) -> Result<(Vec<usize>, Option<EstResult>, bool), String> {
    let pick = |v: &[f64]| -> Vec<f64> { on.iter().map(|&i| v[i]).collect() };
    let codes: Vec<Vec<f64>> = p.codes.iter().map(|c| pick(c)).collect();
    let y = pick(&p.y);
    let x: Vec<Vec<f64>> = p.x.iter().map(|c| pick(c)).collect();
    let (slope, weights) = (p.slope.as_deref().map(pick), p.weights.as_deref().map(pick));
    let show = |s: &str| println!("{s}");
    let verbose = if std::env::var_os("SEP_VERBOSE").is_some() { 2 } else { 0 };
    let ctx = Ctx { threads, verbose, interrupt: &|| false, log: if verbose > 0 { &show } else { &|_| () } };
    let prep = Prep {
        n: y.len(),
        factors: codes.iter().map(|c| FactorValues::Num(c)).collect(),
        absorb: (0..codes.len()).map(|q| AbsorbTerm { factors: vec![q], intercept: true, slopes: if q == 0 && slope.is_some() { vec![0] } else { vec![] }, save: false }).collect(),
        slope_vars: slope.iter().map(Vec::as_slice).collect(),
        weights: weights.as_deref(),
        weight_kind: if weights.is_some() { WeightKind::Pweight } else { WeightKind::None },
        vce: Vce::Robust,
        drop_singletons: true,
        family: Family::Poisson,
        y_for_sep: Some(&y),
        sep_fe: true,
    };
    let mut session = Session::prepare_with(prep, &ctx, if path == Path::Irls { AbsorberKind::Dense } else { AbsorberKind::Fast }).map_err(|e| format!("{e:?}"))?;
    let kept: Vec<usize> = session.kept_index().iter().map(|&i| i as usize).collect();
    let cols: Vec<Vec<f64>> = std::iter::once(&y).chain(&x).map(|v| kept.iter().map(|&i| v[i]).collect()).collect();
    let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    let rows = session.gather(&refs, &ctx).unwrap();
    let offset = p.offset.as_deref().map(|v| {
        let v = pick(v);
        session.gather(&[&kept.iter().map(|&i| v[i]).collect::<Vec<_>>()], &ctx).unwrap()
    });
    let opts = GlmOptions {
        family: Family::Poisson,
        tol,
        maxiter: 1000,
        itol: (0.1 * tol).max(1e-13),
        separation: Separation { relu, mu: path == Path::Mu },
        guess: Guess::Simple,
        log: verbose > 0,
        collinear: GlmCollinear::Ppmlhdfe,
    };
    if p.noconstant {
        // Only the engine interface allows it; its other paths are those of any model.
        let opts = GlmEngineOpts { noconstant: true, tol, itol: opts.itol, maxiter: 1000, separation: opts.separation, ..GlmEngineOpts::default() };
        let out = glm_fit(&mut session, rows, x.len(), offset, &opts, &ctx).map_err(|e| format!("{e:?}"))?;
        return Ok((session.kept_index().iter().map(|&i| on[i as usize]).collect(), Some(out.res), true));
    }
    let (lay, spec) = (Layout::ols(x.len()), Spec::default());
    let (mut complete, mut converged) = (true, true);
    let res = match path {
        Path::Alone => session.glm_separation(rows, &lay, offset, &spec, &opts, &ctx).map(|c| {
            complete = c.complete;
            None
        }),
        Path::Fixest => session.glm_parts(rows, &lay, offset, &spec, &opts, GlmConvention::Fixest, &ctx).map(|(r, parts)| {
            converged = parts.converged;
            Some(r)
        }),
        _ => session.glm(rows, &lay, offset, &spec, &opts, &ctx).map(Some),
    };
    let res = res.map_err(|e| format!("{e:?}"))?;
    if !converged {
        return Err(NOT_CONVERGED.into());
    }
    let kept: Vec<usize> = session.kept_index().iter().map(|&i| on[i as usize]).collect();
    let sure = complete && res.as_ref().is_none_or(|r| r.scalar("separation_complete") != Some(0.0));
    if !sure && !(0..p.y.len()).filter(|&i| p.kept[i]).eq(kept.iter().copied()) {
        return Err("incomplete, sample wrong".into());
    }
    Ok((kept, res, sure))
}

#[test]
fn poisson_fit_drops_exactly_the_separated_observations() {
    let all = problems();
    let (mut bad, mut n_sep, mut worst, mut unsure) = (Vec::new(), 0usize, 0.0f64, 0usize);
    for p in &all {
        let every: Vec<usize> = (0..p.y.len()).collect();
        let want: Vec<usize> = every.iter().copied().filter(|&i| p.kept[i]).collect();
        n_sep += usize::from(p.n_lp > 0);
        // The default tolerance, then a tight one, whose estimates are compared below. (_cons and
        // the VCE use the weights before the last step, so exact ones need that step to be tiny.)
        let mut last = None;
        for tol in [1e-8, 1e-14] {
            last = None;
            let threads = 1 + p.id % 3;
            let found = if tol == 1e-8 { fit(p, &every, true, tol, threads) } else { tight_fit(p, &every, true, threads) };
            let (got, a) = match found {
                Ok(v) => v,
                Err(e) => {
                    bad.push(format!("{} (tol {tol:e}): {e}", p.id));
                    continue;
                }
            };
            if got != want {
                let extra = want.iter().filter(|i| !got.contains(i)).count();
                let missed = got.iter().filter(|i| !want.contains(i)).count();
                let (q, k) = (p.codes.len(), p.x.len());
                bad.push(format!("{} (tol {tol:e}): {q} FEs, k = {k}: {extra} wrongly dropped, {missed} missed of {}", p.id, p.n_lp));
                continue;
            }
            unsure += usize::from(a.scalar("separation_complete") != Some(1.0));
            last = Some(a);
        }
        // The same estimates as a fit on the right sample without any check. The VCE uses the
        // weights before the last step, which moves no row by more than 1e-6.
        let Some(a) = last else { continue };
        let (_, b) = tight_fit(p, &want, false, 1).unwrap();
        // Two regressors that differ by 1e-8 of their size leave fewer digits, and how many depends on the
        // code path of the processor: 1e-7 of the standard error (345) in the coefficients (21.5), and 1e-5 in
        // each standard error. `near_duplicates_have_exact_standard_errors` compares both with exact ones.
        let limits = if p.id == 7016 { [("b", 1e-7 * 345.0 / 22.5), ("V", 4e-5)] } else { [("b", 1e-7), ("V", 2e-6)] };
        for (name, limit) in limits {
            let (ma, mb) = (&a.matrix(name).unwrap().data, &b.matrix(name).unwrap().data);
            for (u, v) in ma.iter().zip(mb) {
                let e = (u - v).abs() / (1.0 + v.abs());
                worst = worst.max(e);
                if e > limit {
                    bad.push(format!("{}: {name} {u} vs {v}", p.id));
                }
            }
        }
    }
    println!("{} problems, {n_sep} with separation beyond the fe rule, largest relative error {worst:.1e}, {} failures, {unsure} unsure", all.len(), bad.len());
    assert!(bad.is_empty(), "{} failures:\n{}", bad.len(), bad.join("\n"));
    assert!(50 * unsure < all.len(), "{unsure} fits were not sure of the right sample");
}

/// Every way through the code reaches the exact sample, and the estimates on it.
#[test]
fn every_path_drops_exactly_the_separated_observations() {
    check_paths("paths", &problems());
}

/// The same with outcomes, weights and exposures over many orders of magnitude (but without the dense
/// reference solver, whose rank rule is not made for them).
#[test]
fn every_path_does_so_with_spread_outcomes_and_weights() {
    check_paths("spread", &problems().into_iter().map(spread).collect::<Vec<_>>());
}

/// Python's `separation_check=["fe", "ir"]`: one run of the check on the sample without singletons, as
/// in pyfixest. What it leaves are at most singletons that its own drops made.
#[test]
fn python_ir_check_drops_exactly_the_separated_observations() {
    let (mut bad, mut n, mut n_sep, mut compared, mut unsure) = (Vec::new(), 0, 0, 0, 0);
    for p in problems().iter().filter(|p| !p.codes.is_empty() && !p.noconstant) {
        n += 1;
        n_sep += usize::from(p.n_lp > 0);
        let input = FitInput {
            n: p.y.len(),
            y: &p.y,
            x: p.x.iter().map(Vec::as_slice).collect(),
            factors: p.codes.iter().map(|c| FactorCol::F64(c)).collect(),
            factor_names: (0..p.codes.len()).map(|q| format!("f{q}")).collect(),
            slopes: p.slope.iter().map(Vec::as_slice).collect(),
            fe: (0..p.codes.len()).map(|q| FeTerm { factors: vec![q], intercept: true, slopes: if q == 0 && p.slope.is_some() { vec![0] } else { vec![] } }).collect(),
            ..FitInput::default()
        };
        let spec = FitSpec {
            model: Model::Poisson,
            flavor: Flavor::Pyfixest,
            fixef_rm: FixefRm::Perfect,
            separation: Separation { relu: true, mu: false },
            glm_tol: 1e-10,
            glm_maxiter: 1000,
            ..FitSpec::default()
        };
        let out = match fit::fit(&input, &spec, &Ctx::quiet(1 + p.id % 3)) {
            Ok(out) => out,
            // As fixest and pyfixest, there is no fit without regressors.
            Err(RfError::InvalidInput(e)) if e.starts_with("all the regressors are collinear") => continue,
            Err(e) => {
                bad.push(format!("{}: {e:?}", p.id));
                continue;
            }
        };
        let got: Vec<usize> = out.obs.iter().map(|&i| i as usize).collect();
        let want: Vec<usize> = (0..p.y.len()).filter(|&i| p.kept[i]).collect();
        unsure += usize::from(out.dropped.separation_open);
        if want.iter().any(|i| !got.contains(i)) {
            bad.push(format!("{}: observations dropped that are not separated", p.id));
        } else if got != want && !out.dropped.separation_open {
            let single = |i: usize| p.codes.iter().any(|c| got.iter().filter(|&&j| c[j] == c[i]).count() == 1);
            if !got.iter().any(|&i| !p.kept[i] && single(i)) {
                bad.push(format!("{}: {} separated observations missed", p.id, got.len() - want.len()));
            }
        } else if got == want && out.collinear.is_empty() && out.stats.converged {
            let (_, truth) = tight_fit(p, &want, false, 1).unwrap();
            compared += 1;
            for (j, (u, v)) in out.coef.iter().zip(&truth.matrix("b").unwrap().data).enumerate() {
                if (u - v).abs() > 1e-4 * (1.0 + v.abs()) {
                    bad.push(format!("{}: b[{j}] {u} vs {v}", p.id));
                }
            }
        }
    }
    println!("ir check: {n} problems, {} failures, {unsure} unsure, {n_sep} with separation beyond the fe rule, {compared} estimates compared", bad.len());
    assert!(bad.is_empty(), "{} failures:\n{}", bad.len(), bad.join("\n"));
    assert!(25 * unsure < n, "{unsure} fits were not sure of the right sample");
}

fn check_paths(what: &str, all: &[Problem]) {
    let (mut bad, mut open, mut unsure) = (Vec::new(), 0usize, 0usize);
    for p in all {
        let every: Vec<usize> = (0..p.y.len()).collect();
        let want: Vec<usize> = every.iter().copied().filter(|&i| p.kept[i]).collect();
        let truth = tight_fit(p, &want, false, 1).ok().map(|(_, v)| v);
        if let Some(truth) = truth.as_ref().filter(|_| std::env::var_os("SEP_PRINT").is_some()) {
            let (b, se) = estimates(truth);
            println!("TRUTH {} {b:?} {se:?} {:?}", p.id, truth.notes);
        }
        for path in [Path::Newton, Path::Irls, Path::Mu, Path::Fixest, Path::Alone] {
            if path == Path::Irls && p.weights.is_some() {
                continue;
            }
            let (got, res, sure) = match fit_by(path, p, &every, true, 1e-8, 1 + p.id % 3) {
                Ok(v) => v,
                // An honest answer of fixest's own iterations on the most uneven samples.
                Err(e) if path == Path::Fixest && p.weights.is_some() && e == NOT_CONVERGED => {
                    open += 1;
                    continue;
                }
                // The decomposition of the dense solver, which only tests use, can fail.
                Err(e) if path == Path::Irls && e.contains("not finite") => continue,
                // Two regressors that differ by 1e-8 of their size.
                Err(e) if p.id == 7016 && p.weights.is_some() && (e.starts_with("Code(430") || e.starts_with("incomplete")) => continue,
                // Fitted means of e^-200 next to ordinary ones: whether the fit that is to confirm the first one
                // settles depends on the last digit of the data, and so on the platform's `exp` and `ln` (with
                // MSVC's it does not). It may be refused, but every fit that comes back must be right.
                Err(e) if p.id == 320 && p.weights.is_some() && e.starts_with("Code(430") => continue,
                // Nor is there a fit on the right sample from the start.
                Err(e) if truth.is_none() && (e == NOT_CONVERGED || e.starts_with("Code(430") || e.starts_with("incomplete")) => continue,
                Err(e) => {
                    bad.push(format!("{} {path:?}: {e}", p.id));
                    continue;
                }
            };
            if got != want {
                let extra = want.iter().filter(|i| !got.contains(i)).count();
                let missed = got.iter().filter(|i| !want.contains(i)).count();
                bad.push(format!("{} {path:?}: {} FEs, k = {}: {extra} wrongly dropped, {missed} missed of {}", p.id, p.codes.len(), p.x.len(), p.n_lp));
                continue;
            }
            unsure += usize::from(!sure);
            let Some(res) = res else { continue };
            let Some(truth) = &truth else {
                if !sure {
                    continue;
                }
                bad.push(format!("{} {path:?}: a fit, though there is none at any tolerance on the right sample", p.id));
                continue;
            };
            // A fit may be less accurate if it says so, and by how much; so may the tight one.
            let claim = stated_accuracy(&res).unwrap_or(0.0) + stated_accuracy(truth).unwrap_or(0.0);
            let claim_se = stated_se_accuracy(&res).unwrap_or(0.0) + stated_se_accuracy(truth).unwrap_or(0.0);
            let ((got_b, got_se), (b, se)) = (estimates(&res), estimates(truth));
            for (j, (u, v)) in got_b.iter().zip(&b).enumerate() {
                // That of a fit that is all but perfect is rounding error.
                if (got_se[j] - se[j]).abs() > (5e-5 + claim_se) * se[j] + 1e-9 * v.abs() {
                    bad.push(format!("{} {path:?}: standard error {j}: {} vs {} (notes: {:?})", p.id, got_se[j], se[j], res.notes));
                }
                let size = v.abs().max(se[j]);
                if (u - v).abs() > (1e-5 * (1.0 + v.abs())).max(claim * size) {
                    bad.push(format!("{} {path:?}: b[{j}] {u} vs {v} (size {size:.1e}, notes: {:?})", p.id, res.notes));
                }
            }
        }
    }
    println!("{what}: {} problems, {} failures", all.len(), bad.len());
    println!("{open} fits under the fixest conventions reported that they did not converge, {unsure} fits were not sure of the right sample");
    assert!(bad.is_empty(), "{} failures:\n{}", bad.len(), bad.join("\n"));
    assert!(20 * open < all.len() + 20, "{open} fits under the fixest conventions did not converge");
    assert!(10 * unsure < all.len(), "{unsure} fits on five paths were not sure of the right sample");
}

/// Compares the estimates on every path with those of fits in 60-digit arithmetic. Lines of `file`: the
/// coefficients (0: collinear with the fixed effects) and the robust standard errors, a `|`, the model and,
/// for one whose y and weights are to be spread out, `|spread`. Models that double precision cannot tell,
/// `open`, may be refused. Returns the number of fits.
fn compare_with_exact(file: &str, open: &[usize]) -> usize {
    let text = std::fs::read_to_string(format!("{}/tests/data/{file}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let mut fits = 0;
    for line in text.lines() {
        let f: Vec<&str> = line.split('|').collect();
        let (exact, mut p) = (nums(f[0]), parse(f[1]).remove(0));
        if f.get(2) == Some(&"spread") {
            p = spread(p);
        }
        let every: Vec<usize> = (0..p.y.len()).collect();
        for path in [Path::Newton, Path::Irls, Path::Mu, Path::Fixest] {
            if path == Path::Irls && p.weights.is_some() {
                continue;
            }
            let res = match fit_by(path, &p, &every, true, 1e-8, 1) {
                Ok((_, res, _)) => res.unwrap(),
                Err(e) if open.contains(&p.id) && (e == NOT_CONVERGED || e.starts_with("Code(430")) => continue,
                Err(e) => panic!("{} {path:?}: {e}", p.id),
            };
            let (b, se) = estimates(&res);
            let (want_b, want_se) = exact.split_at(exact.len() / 2);
            for (j, (want, size)) in want_b.iter().zip(want_se).enumerate() {
                let most = stated_accuracy(&res).unwrap_or(2e-6) * want.abs().max(*size);
                assert!((b[j] - want).abs() <= most, "{} {path:?}: b[{j}] {} vs {want}, notes: {:?}", p.id, b[j], res.notes);
                // About 1e-5: up to 1.5e-5 were seen for 7016 after changes in the last digit of the data.
                let most = stated_se_accuracy(&res).unwrap_or(if p.id == 7016 { 2e-5 } else { 1e-5 }) * size;
                assert!((se[j] - size).abs() <= most, "{} {path:?}: standard error {j}: {} vs {size}, notes: {:?}", p.id, se[j], res.notes);
            }
            fits += 1;
        }
    }
    fits
}

/// Estimates that depend on observations with fitted means of 1e-9 standard deviations of y and less, not far
/// above or below the least mean that the solvers let an observation have (2e-14). That bound moved the
/// coefficients by up to 4e-3 and the standard errors by up to 98 percent without a warning.
#[test]
fn bound_on_low_means_does_not_move_the_estimates() {
    let fits = compare_with_exact("sep_low_means.csv", &[276, 444]);
    assert!(fits >= 21, "only {fits} fits");
}

/// Regressors that hardly differ, but for observations that are fitted next to perfectly: rounding errors in
/// (X'WX)^-1 M (X'WX)^-1 were larger than the variances.
#[test]
fn near_duplicates_have_exact_standard_errors() {
    assert_eq!(compare_with_exact("sep_near_duplicates.csv", &[]), 33);
}

/// A model that is too close to a separated one to tell in double precision: the regressor (or a slope
/// of the first fixed effect) is 1 to 2 on some rows with y = 0, and `tiny` times that on the others.
fn nearly_separated(tiny: f64, slope: bool) -> Problem {
    let (n, g1, g2) = (120, 12, 5);
    let mut state = 77u64;
    let mut unit = || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as f64 + 0.5) / (1u64 << 31) as f64
    };
    let y: Vec<f64> = (0..n).map(|i| if i >= 3 * g1 && unit() < 0.4 { 0.0 } else { (1.0 + 4.0 * unit()).floor() }).collect();
    let odd: Vec<bool> = y.iter().map(|&y| y == 0.0 && unit() < 0.5).collect();
    let v: Vec<f64> = odd.iter().map(|&odd| (1.0 + unit()) * if odd { 1.0 } else { tiny }).collect();
    let other: Vec<f64> = (0..n).map(|_| unit() - 0.5).collect();
    let mut p = Problem {
        id: 0,
        n_lp: 0,
        codes: vec![(0..n).map(|i| (i % g1) as f64).collect(), (0..n).map(|i| ((i / g1 + i) % g2) as f64).collect()],
        x: vec![other],
        y,
        kept: odd.iter().map(|&odd| !(odd && tiny == 0.0)).collect(),
        slope: None,
        noconstant: false,
        weights: None,
        offset: None,
    };
    if slope { p.slope = Some(v) } else { p.x.push(v) }
    p
}

/// Such a sample is never changed without proof, and a fit whose estimates cannot be had to the usual
/// accuracy says so: it fails, or warns.
#[test]
fn what_cannot_be_told_is_not_dropped() {
    for slope in [false, true] {
        for tiny in [0.0, 1e-13, 1e-11, 1e-9, 1e-7, 1e-5] {
            let p = nearly_separated(tiny, slope);
            let every: Vec<usize> = (0..p.y.len()).collect();
            let want: Vec<usize> = every.iter().copied().filter(|&i| p.kept[i]).collect();
            for path in [Path::Newton, Path::Irls, Path::Fixest] {
                let what = format!("slope {slope}, {tiny:e}, {path:?}");
                let (kept, res) = match fit_by(path, &p, &every, true, 1e-8, 1) {
                    Ok((kept, res, true)) => (kept, res.unwrap()),
                    // The estimates come with e(separation_complete) = 0 and a warning.
                    Ok((_, _, false)) => {
                        assert!(tiny > 0.0 && tiny < 1e-6, "{what}: not sure of the sample");
                        continue;
                    }
                    Err(e) => {
                        assert!(e == NOT_CONVERGED || e.starts_with("Code(430"), "{what}: {e}");
                        assert!(tiny > 0.0 && tiny < 1e-6, "{what}: {e}");
                        continue;
                    }
                };
                assert!(tiny == 0.0 || tiny > 1e-8, "{what}: no sign of trouble");
                assert_eq!(kept, want, "{what}");
                assert_eq!(res.scalar("separation_complete"), Some(1.0), "{what}");
                // The estimates of fits in 60-digit arithmetic, which for the nearly separated regressor go
                // with 1 / tiny.
                let (mut want_b, mut want_se) = match (slope, tiny) {
                    (_, 0.0) => continue,
                    (true, 1e-7) => (vec![-0.0165439005365781], vec![0.1685157231]),
                    (true, _) => (vec![-0.0165360391359821], vec![0.1685162288]),
                    (false, _) => (vec![0.104167238768114], vec![0.1799025032]),
                };
                if !slope {
                    want_b.push(-0.005968630071747 / tiny);
                    want_se.push(0.1891715697 / tiny);
                }
                let (b, se) = estimates(&res);
                for (j, (want, size)) in want_b.iter().zip(&want_se).enumerate() {
                    let most = stated_accuracy(&res).unwrap_or(2e-6) * want.abs().max(*size);
                    assert!((b[j] - want).abs() <= most, "{what}: b[{j}] {} vs {want}, notes: {:?}", b[j], res.notes);
                    let most = stated_se_accuracy(&res).unwrap_or(1e-5) * size;
                    assert!((se[j] - size).abs() <= most, "{what}: standard error {j}: {} vs {size}, notes: {:?}", se[j], res.notes);
                }
            }
        }
    }
}

/// Models with nearly identical regressors whose difference is what separates observations. Double precision
/// cannot prove that, and the check used to report such samples as complete: N counted the separated
/// observations, and the standard errors were up to 0.23 percent too small without a warning.
#[test]
fn separated_observations_are_not_kept_in_silence() {
    let text = std::fs::read_to_string(format!("{}/tests/data/sep_near_identical.csv", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let mut warned = 0;
    for line in text.lines() {
        let (model, spreads) = line.strip_suffix("|spread").map_or((line, false), |m| (m, true));
        let p = parse(model).remove(0);
        let p = if spreads { spread(p) } else { p };
        let every: Vec<usize> = (0..p.y.len()).collect();
        let want: Vec<usize> = every.iter().copied().filter(|&i| p.kept[i]).collect();
        for path in [Path::Newton, Path::Irls, Path::Mu, Path::Fixest, Path::Alone] {
            if path == Path::Irls && p.weights.is_some() {
                continue;
            }
            match fit_by(path, &p, &every, true, 1e-8, 1) {
                Ok((kept, ..)) => assert_eq!(kept, want, "{} {path:?}", p.id),
                Err(e) => {
                    assert!(e.starts_with("incomplete") || e == NOT_CONVERGED || e.starts_with("Code(430"), "{} {path:?}: {e}", p.id);
                    warned += 1;
                }
            }
        }
    }
    assert!(warned > 0, "nothing left to warn about");
}
