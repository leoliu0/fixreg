//! SlopeSolver (plan Phase 7) against the dense explicit-dummy oracle.

use fixreg_core::absorber::{Absorber, FeCoefs, SolveInfo, SolveOpts};
use fixreg_core::gather::{gather_rows, to_kept_order};
use fixreg_core::par::with_pool;
use fixreg_core::rng::SplitMix64;
use fixreg_core::slopes::SlopeSolver;
use fixreg_core::solve::SolverConfig;
use fixreg_core::{AbsorbTerm, AbsorberKind, Ctx, Family, FactorValues, Prep, Session, Vce, WeightKind};

/// (factor indices, intercept, slope variable indices).
type TermSpec = (Vec<usize>, bool, Vec<usize>);

struct Design {
    factors: Vec<Vec<f64>>,
    slopes: Vec<Vec<f64>>,
    terms: Vec<TermSpec>,
    w: Option<Vec<f64>>,
    seed: u64,
}

fn normal(rng: &mut SplitMix64) -> f64 {
    let u1 = rng.next_f64().max(1e-300);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * rng.next_f64()).cos()
}

/// indiv x year panel; firm random (or a band on a ring); slopes x (constant within every 7th
/// indiv: degenerate levels) and z.
fn panel(nindiv: usize, nyear: usize, nfirm: usize, band: bool, weighted: bool, seed: u64) -> Design {
    let mut rng = SplitMix64::new(seed);
    let n = nindiv * nyear;
    let indiv: Vec<f64> = (0..n).map(|i| (i / nyear) as f64).collect();
    let year: Vec<f64> = (0..n).map(|i| (i % nyear) as f64).collect();
    let firm: Vec<f64> = (0..n)
        .map(|i| if band { ((i / nyear * nfirm / nindiv + i % 3) % nfirm) as f64 } else { (rng.next_u64() % nfirm as u64) as f64 })
        .collect();
    let x: Vec<f64> = (0..n).map(|i| if (i / nyear) % 7 == 0 { 1.5 } else { 2.0 + normal(&mut rng) }).collect();
    let z: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
    let w = weighted.then(|| (0..n).map(|_| 0.5 + rng.next_f64()).collect());
    Design { factors: vec![indiv, year, firm], slopes: vec![x, z], terms: Vec::new(), w, seed }
}

fn with_terms(mut d: Design, terms: &[TermSpec]) -> Design {
    d.terms = terms.to_vec();
    d
}

fn prep(d: &Design) -> Prep<'_> {
    Prep {
        n: d.factors[0].len(),
        factors: d.factors.iter().map(|f| FactorValues::Num(f)).collect(),
        absorb: d.terms.iter().map(|(f, i, s)| AbsorbTerm { factors: f.clone(), intercept: *i, slopes: s.clone(), save: true }).collect(),
        slope_vars: d.slopes.iter().map(Vec::as_slice).collect(),
        weights: d.w.as_deref(),
        weight_kind: if d.w.is_some() { WeightKind::Aweight } else { WeightKind::None },
        vce: Vce::Unadjusted,
        drop_singletons: true,
        family: Family::Gaussian,
        y_for_sep: None,
        sep_fe: false,
    }
}

/// Random columns (kept order): noise plus intercept and slope effects of every term.
fn columns(s: &Session, r: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = SplitMix64::new(seed);
    let n = s.n();
    (0..r)
        .map(|_| {
            let mut v: Vec<f64> = (0..n).map(|_| normal(&mut rng) + 5.0).collect();
            for t in s.terms() {
                if t.intercept {
                    let eff: Vec<f64> = (0..t.g).map(|_| 3.0 * normal(&mut rng)).collect();
                    for i in 0..n {
                        v[i] += eff[t.codes[i] as usize];
                    }
                }
                for x in &t.slopes {
                    let eff: Vec<f64> = (0..t.g).map(|_| normal(&mut rng)).collect();
                    for i in 0..n {
                        v[i] += eff[t.codes[i] as usize] * x[i];
                    }
                }
            }
            v
        })
        .collect()
}

fn opts() -> SolveOpts {
    SolveOpts { tol: 1e-12, maxiter: 10_000, want_coefs: true }
}

struct Pair {
    dense: Session,
    fast: SlopeSolver,
    cols: Vec<Vec<f64>>,
}

fn setup(d: &Design, cfg: SolverConfig, r: usize) -> Pair {
    let ctx = Ctx::quiet(4);
    let dense = Session::prepare_with(prep(d), &ctx, AbsorberKind::Dense).unwrap();
    let cols = columns(&dense, r, d.seed);
    let terms = dense.terms().to_vec();
    let fast = with_pool(4, |pool| SlopeSolver::new(&terms, dense.weights(), dense.n(), cfg, pool, &ctx)).unwrap().unwrap();
    Pair { dense, fast, cols }
}

/// Kept-order columns of a row-order block.
fn split(rows: &[f64], order: &[u32], r: usize) -> Vec<Vec<f64>> {
    (0..r).map(|j| to_kept_order(order, &(0..order.len()).map(|i| rows[i * r + j]).collect::<Vec<_>>())).collect()
}

/// Residualizes with both absorbers: (fast, dense) kept-order residuals and the fast info.
fn run(p: &mut Pair, warm: Option<&FeCoefs>) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, SolveInfo) {
    let ctx = Ctx::quiet(4);
    let r = p.cols.len();
    let refs: Vec<&[f64]> = p.cols.iter().map(Vec::as_slice).collect();
    with_pool(4, |pool| {
        let mut rows_d = gather_rows(p.dense.row_order(), &refs, pool).unwrap();
        p.dense.absorber_mut().residualize(&mut rows_d, r, &opts(), None, pool, &ctx).unwrap();
        let mut rows_f = gather_rows(p.fast.row_order(), &refs, pool).unwrap();
        let info = p.fast.residualize(&mut rows_f, r, &opts(), warm, pool, &ctx).unwrap();
        (split(&rows_f, p.fast.row_order(), r), split(&rows_d, p.dense.row_order(), r), info)
    })
    .unwrap()
}

fn max_rel(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let scale = y.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
            x.iter().zip(y).fold(0.0f64, |m, (p, q)| m.max((p - q).abs())) / scale
        })
        .fold(0.0, f64::max)
}

/// Checks `cfg` and the same configuration with large blocks pulled through the n x R scratch.
fn check(d: &Design, cfg: SolverConfig, r: usize) -> SolveInfo {
    let mut first = None;
    for c in [cfg, SolverConfig { acc_bytes_max: 0, ..cfg }] {
        let mut p = setup(d, c, r);
        let (f, dn, info) = run(&mut p, None);
        let err = max_rel(&f, &dn);
        assert!(err <= 1e-9, "max rel error {err:e} (iterations {}, escalated {}, {c:?}, terms {:?})", info.iterations, info.escalated, d.terms);
        first.get_or_insert(info);
    }
    first.expect("ran")
}

fn limit(small_limit: usize) -> SolverConfig {
    SolverConfig { small_limit, ..SolverConfig::default() }
}

const INDIV: usize = 0;
const YEAR: usize = 1;
const FIRM: usize = 2;
const X: usize = 0;
const Z: usize = 1;

fn t(f: usize, icpt: bool, s: &[usize]) -> TermSpec {
    (vec![f], icpt, s.to_vec())
}

#[test]
fn intercepts_plus_firm_slopes() {
    let d = with_terms(panel(200, 8, 40, false, false, 1), &[t(INDIV, true, &[]), t(YEAR, true, &[]), t(FIRM, true, &[X])]);
    let info = check(&d, SolverConfig::default(), 3);
    assert!(info.iterations <= 3, "dense exact path took {} iterations", info.iterations);
    check(&d, limit(0), 3);
    check(&d, limit(30), 2);
}

#[test]
fn slope_terms_with_and_without_intercepts() {
    let base = || panel(150, 8, 30, false, true, 2);
    // indiv##c.x with year: E = year (the only intercept-only term), indiv is a width-2 block.
    let d = with_terms(base(), &[t(INDIV, true, &[X]), t(YEAR, true, &[])]);
    check(&d, SolverConfig::default(), 2);
    check(&d, limit(0), 2);
    // firm#c.x (no intercept) with indiv.
    let d = with_terms(base(), &[t(FIRM, false, &[X]), t(INDIV, true, &[])]);
    check(&d, SolverConfig::default(), 2);
    check(&d, limit(0), 2);
    // No intercept-only term: E = indiv#c.x (most levels), firm#c.z a block.
    let d = with_terms(base(), &[t(INDIV, false, &[X]), t(FIRM, false, &[Z])]);
    check(&d, SolverConfig::default(), 2);
    check(&d, limit(0), 2);
    // Two slopes on two terms plus an interaction term.
    let mut d = with_terms(base(), &[t(INDIV, true, &[]), t(FIRM, true, &[X, Z])]);
    d.terms.push((vec![YEAR, FIRM], true, vec![]));
    check(&d, SolverConfig::default(), 2);
    check(&d, limit(0), 2);
}

#[test]
fn single_slope_term_is_closed_form() {
    let d = with_terms(panel(200, 6, 10, false, true, 3), &[t(INDIV, true, &[X, Z])]);
    let info = check(&d, SolverConfig::default(), 2);
    assert_eq!(info.iterations, 1);
    let d = with_terms(panel(200, 6, 10, false, false, 4), &[t(INDIV, false, &[X])]);
    assert_eq!(check(&d, SolverConfig::default(), 1).iterations, 1);
}

#[test]
fn band_firm_slopes_escalate_to_sparse_cholesky() {
    let d = with_terms(panel(400, 6, 300, true, false, 5), &[t(INDIV, true, &[]), t(YEAR, true, &[]), t(FIRM, true, &[X])]);
    let info = check(&d, limit(20), 2);
    assert!(info.escalated, "band design must escalate ({} iterations)", info.iterations);
    assert!(info.iterations <= 40, "band design took {} iterations", info.iterations);
    // Budgets exceeded: block Jacobi only, still accurate to the tolerance.
    let info = check(&d, SolverConfig { max_block_nnz: 0, ..limit(20) }, 1);
    assert!(!info.escalated, "nothing to escalate to within a zero budget");
}

#[test]
fn set_weights_warm_start_and_refactor() {
    let d = with_terms(panel(300, 6, 200, true, true, 6), &[t(INDIV, true, &[]), t(FIRM, true, &[X])]);
    for cfg in [SolverConfig::default(), limit(0), SolverConfig { acc_bytes_max: 0, ..limit(0) }] {
        let mut p = setup(&d, cfg, 2);
        let (f, dn, info0) = run(&mut p, None);
        assert!(max_rel(&f, &dn) <= 1e-9);
        let coefs = {
            let ctx = Ctx::quiet(4);
            let refs: Vec<&[f64]> = p.cols.iter().map(Vec::as_slice).collect();
            with_pool(4, |pool| {
                let mut rows = gather_rows(p.fast.row_order(), &refs, pool).unwrap();
                p.fast.residualize(&mut rows, 2, &opts(), None, pool, &ctx).unwrap().coefs.unwrap()
            })
            .unwrap()
        };
        let mut rng = SplitMix64::new(61);
        for round in 0..3 {
            let wk: Vec<f64> = (0..p.dense.n()).map(|_| 0.3 + 2.0 * rng.next_f64()).collect();
            let ctx = Ctx::quiet(4);
            with_pool(4, |pool| {
                let wf: Vec<f64> = p.fast.row_order().iter().map(|&k| wk[k as usize]).collect();
                p.fast.set_weights(Some(&wf), pool, &ctx).unwrap();
                let wd: Vec<f64> = p.dense.row_order().iter().map(|&k| wk[k as usize]).collect();
                p.dense.absorber_mut().set_weights(Some(&wd), pool, &ctx).unwrap();
            })
            .unwrap();
            if round == 2 {
                p.fast.request_refactor();
            }
            let (f, dn, info) = run(&mut p, Some(&coefs));
            let err = max_rel(&f, &dn);
            assert!(err <= 1e-9, "after set_weights (round {round}, {cfg:?}): {err:e} ({} iterations, first {})", info.iterations, info0.iterations);
        }
    }
}

#[test]
fn fit_rows_and_term_values_reconstruct_the_fit() {
    let d = with_terms(panel(150, 8, 25, false, true, 7), &[t(INDIV, true, &[]), t(YEAR, true, &[]), t(FIRM, true, &[X, Z])]);
    for cfg in [SolverConfig::default(), limit(0)] {
        let mut p = setup(&d, cfg, 2);
        let ctx = Ctx::quiet(4);
        let refs: Vec<&[f64]> = p.cols.iter().map(Vec::as_slice).collect();
        let (resid, coefs, fits) = with_pool(4, |pool| {
            let mut rows = gather_rows(p.fast.row_order(), &refs, pool).unwrap();
            let coefs = p.fast.residualize(&mut rows, 2, &opts(), None, pool, &ctx).unwrap().coefs.unwrap();
            let fits: Vec<Vec<f64>> = (0..2).map(|j| to_kept_order(p.fast.row_order(), &p.fast.fit_rows(&coefs, j, pool))).collect();
            (split(&rows, p.fast.row_order(), 2), coefs, fits)
        })
        .unwrap();
        let terms = p.dense.terms().to_vec();
        for j in 0..2 {
            let scale = p.cols[j].iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for i in 0..p.dense.n() {
                let e = (p.cols[j][i] - resid[j][i] - fits[j][i]).abs();
                assert!(e <= 1e-9 * scale, "fit_rows: row {i} col {j}: {e:e}");
            }
            let vals = p.fast.term_values(&coefs, j);
            assert_eq!(vals.len(), terms.iter().map(|t| usize::from(t.intercept) + t.slopes.len()).sum::<usize>());
            let mut slot = 0;
            let mut recon = vec![0.0; p.dense.n()];
            for t in &terms {
                if t.intercept {
                    for i in 0..p.dense.n() {
                        recon[i] += vals[slot][t.codes[i] as usize];
                    }
                    slot += 1;
                }
                for x in &t.slopes {
                    for i in 0..p.dense.n() {
                        recon[i] += vals[slot][t.codes[i] as usize] * x[i];
                    }
                    slot += 1;
                }
            }
            for i in 0..p.dense.n() {
                assert!((recon[i] - fits[j][i]).abs() <= 1e-9 * scale, "term_values: row {i}");
            }
            // Normalization: the year intercept has weighted mean 0.
            let w = p.dense.weights().unwrap();
            let year = &terms[1];
            let mean: f64 = (0..p.dense.n()).map(|i| w[i] * vals[1][year.codes[i] as usize]).sum::<f64>() / w.iter().sum::<f64>();
            assert!(mean.abs() <= 1e-9 * scale, "year mean {mean:e}");
        }
    }
}

#[test]
fn session_fast_path_handles_slopes() {
    let d = with_terms(panel(150, 8, 25, false, false, 8), &[t(INDIV, true, &[]), t(FIRM, true, &[X])]);
    let ctx = Ctx::quiet(3);
    let fast = Session::prepare(prep(&d), &ctx).unwrap();
    let dense = Session::prepare_with(prep(&d), &ctx, AbsorberKind::Dense).unwrap();
    assert_eq!(fast.keep(), dense.keep());
    let cols = columns(&dense, 2, 9);
    let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
    let mut fast = fast;
    let mut dense = dense;
    let (rf, rd) = with_pool(3, |pool| {
        let mut rf = gather_rows(fast.row_order(), &refs, pool).unwrap();
        fast.absorber_mut().residualize(&mut rf, 2, &opts(), None, pool, &ctx).unwrap();
        let mut rd = gather_rows(dense.row_order(), &refs, pool).unwrap();
        dense.absorber_mut().residualize(&mut rd, 2, &opts(), None, pool, &ctx).unwrap();
        (rf, rd)
    })
    .unwrap();
    let err = max_rel(&split(&rf, fast.row_order(), 2), &split(&rd, dense.row_order(), 2));
    assert!(err <= 1e-9, "{err:e}");
}

/// Sizes of towns (`a`) in a panel of towns (`b`), and slopes on a code of the town: for each group of connected
/// towns the slopes of `a` contain the code, and so do the effects of `b`. With two or three rows per level
/// little information is left about many effects, or none, and rounding can hide which. Some samples are
/// explained altogether.
#[test]
fn residuals_are_orthogonal_to_slopes_with_little_information() {
    for case in 0..36u64 {
        let mut rng = SplitMix64::new(4100 + case);
        let (mut a, mut b, mut x) = (Vec::new(), Vec::new(), Vec::new());
        for town in 0..850u64 {
            let code = if case % 2 == 0 { 1 + rng.next_u64() % 106 } else { 40 + rng.next_u64() % 40 };
            for _ in 0..2 + rng.next_u64() % 3 * (rng.next_u64() % 2) {
                a.push((rng.next_u64() % [880, 1000, 1150][case as usize % 3]) as f64);
                b.push(town as f64);
                x.push(code as f64);
            }
        }
        let d = Design { factors: vec![a, b], slopes: vec![x], terms: vec![t(0, true, &[0]), t(1, true, &[])], w: None, seed: case };
        let ctx = Ctx::quiet(2);
        let s = Session::prepare_with(prep(&d), &ctx, AbsorberKind::Dense).unwrap();
        let (n, terms) = (s.n(), s.terms().to_vec());
        with_pool(2, |pool| {
            let mut fast = SlopeSolver::new(&terms, None, n, SolverConfig::default(), pool, &ctx).unwrap();
            let order = fast.row_order().to_vec();
            let y: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
            let size: Vec<f64> = (0..n).map(|_| 1.5 * normal(&mut rng)).collect();
            for step in 0..8 {
                // Weights as in a Poisson fit that approaches its means.
                let w: Vec<f64> = size.iter().map(|s| (s * (1.0 - 0.5f64.powi(step))).exp()).collect();
                if step > 0 {
                    fast.set_weights(Some(&order.iter().map(|&i| w[i as usize]).collect::<Vec<_>>()), pool, &ctx).unwrap();
                }
                let mut rows: Vec<f64> = order.iter().map(|&i| y[i as usize]).collect();
                fast.residualize(&mut rows, 1, &SolveOpts { tol: 1e-9, maxiter: 10_000, want_coefs: false }, None, pool, &ctx).unwrap();
                let e = to_kept_order(&order, &rows);
                let ss = |e: &[f64]| e.iter().zip(&w).map(|(e, w)| w * e * e).sum::<f64>().sqrt();
                let allowed = 1e-8 * ss(&e) + 1e-12 * ss(&y);
                for t in &terms {
                    let mut sums = vec![[0.0f64; 5]; t.g];
                    for i in 0..n {
                        let x = t.slopes.first().map_or(0.0, |x| x[i]);
                        let v = [w[i], w[i] * x, w[i] * x * x, w[i] * e[i], w[i] * x * e[i]];
                        sums[t.codes[i] as usize].iter_mut().zip(v).for_each(|(s, v)| *s += v);
                    }
                    for [w, wx, wxx, we, wxe] in sums {
                        let (level, var) = (we.abs() / w.sqrt(), wxx - wx / w * wx);
                        let slope = if var > 1e-9 * wxx { (wxe - wx / w * we).abs() / var.sqrt() } else { 0.0 };
                        assert!(level.max(slope) <= allowed, "case {case} step {step}: {level:.1e} {slope:.1e}, allowed {allowed:.1e}");
                    }
                }
            }
        })
        .unwrap();
    }
}

/// Firm slopes of a date (20101231), its square and its cube, without intercepts, next to effects of the date: solved
/// on the rows, which must also end for a variable that the fixed effects explain, of which only rounding is left.
#[test]
fn slopes_of_a_date_and_its_powers() {
    for case in 0..12u64 {
        let mut rng = SplitMix64::new(3700 + case);
        let (mut firm, mut end, mut start, mut date) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for f in 0..55u64 {
            let (first, years) = (1987 + rng.next_u64() % 20, 2 + rng.next_u64() % 4);
            let month = [331, 630, 1231][(rng.next_u64() % 3) as usize];
            for y in first..first + years {
                firm.push(f as f64);
                end.push((rng.next_u64() % 6) as f64);
                start.push((rng.next_u64() % 7) as f64);
                date.push((y * 10_000 + month) as f64);
            }
        }
        let n = date.len();
        let y: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let explained: Vec<f64> = (0..n).map(|i| 2e7 + 1e4 * start[i] + end[i]).collect();
        let w: Vec<f64> = (0..n).map(|_| 0.5 + rng.next_f64()).collect();
        let powers: Vec<Vec<f64>> = (1..4).map(|p| date.iter().map(|d| d.powi(p)).collect()).collect();
        let d = Design { factors: vec![firm.clone(), end, start], slopes: powers.clone(), terms: vec![t(0, false, &[0, 1, 2]), t(1, true, &[]), t(2, true, &[])], w: None, seed: case };
        let ctx = Ctx::quiet(2);
        let s = Session::prepare_with(prep(&d), &ctx, AbsorberKind::Dense).unwrap();
        assert_eq!(s.n(), n);
        with_pool(2, |pool| {
            let mut fast = SlopeSolver::new(s.terms(), None, n, SolverConfig::default(), pool, &ctx).unwrap();
            let order = fast.row_order().to_vec();
            for weights in [None, Some(&w)] {
                if let Some(w) = weights {
                    fast.set_weights(Some(&order.iter().map(|&i| w[i as usize]).collect::<Vec<_>>()), pool, &ctx).unwrap();
                }
                let w = |i: usize| weights.map_or(1.0, |w| w[i]);
                let solve = |fast: &mut SlopeSolver, v: &[f64]| {
                    let mut rows: Vec<f64> = order.iter().map(|&i| v[i as usize]).collect();
                    fast.residualize(&mut rows, 1, &SolveOpts { tol: 1e-8, maxiter: 2_000, want_coefs: false }, None, pool, &ctx).unwrap();
                    to_kept_order(&order, &rows)
                };
                let size = |v: &[f64]| (0..n).map(|i| w(i) * v[i] * v[i]).sum::<f64>().sqrt();
                let rest = solve(&mut fast, &explained);
                assert!(size(&rest) <= 1e-11 * size(&explained), "case {case}: {:.1e} left", size(&rest) / size(&explained));
                let e = solve(&mut fast, &y);
                for f in 0..55 {
                    let rows: Vec<usize> = (0..n).filter(|&i| firm[i] == f as f64).collect();
                    let mut basis: Vec<Vec<f64>> = Vec::new();
                    for x in &powers {
                        let mut v: Vec<f64> = rows.iter().map(|&i| w(i).sqrt() * x[i]).collect();
                        let whole = v.iter().map(|v| v * v).sum::<f64>().sqrt();
                        for _ in 0..3 {
                            for q in &basis {
                                let by: f64 = q.iter().zip(&v).map(|(q, v)| q * v).sum();
                                v.iter_mut().zip(q).for_each(|(v, q)| *v -= by * q);
                            }
                        }
                        let left = v.iter().map(|v| v * v).sum::<f64>().sqrt();
                        if left > 1e-8 * whole {
                            basis.push(v.iter().map(|v| v / left).collect());
                        }
                    }
                    for q in &basis {
                        let by: f64 = rows.iter().zip(q).map(|(&i, q)| w(i).sqrt() * e[i] * q).sum();
                        assert!(by.abs() <= 1e-7 * size(&e) + 1e-12 * size(&y), "case {case} firm {f}: {by:.1e} of {:.1e}", size(&e));
                    }
                }
            }
        })
        .unwrap();
    }
}

/// Year intercepts and slopes and firm slopes without intercepts of the same variable, whose mean is 2^p: one
/// direction is redundant, so that its rows are rounding errors. Solved along it, 1e-3 of the residuals went
/// missing with nothing to show, as they were still orthogonal to the fixed effects.
#[test]
fn redundant_directions_take_nothing_from_the_residuals() {
    const FIRMS: usize = 60;
    const YEARS: usize = 10;
    for case in 0..6u64 {
        let mut rng = SplitMix64::new(500 + case);
        let n = 2 * FIRMS * YEARS;
        let (firm, year): (Vec<usize>, Vec<usize>) = (0..n).map(|i| (i % FIRMS, i / (2 * FIRMS))).unzip();
        let z: Vec<f64> = (0..n).map(|i| normal(&mut rng) + firm[i] as f64 / 30.0).collect();
        let y: Vec<f64> = (0..n).map(|i| normal(&mut rng) + 0.5 * z[i] * (year[i] as f64 - 5.0) + firm[i] as f64 / 20.0).collect();
        let w: Vec<f64> = (0..n).map(|_| if case % 2 == 0 { 1.0 } else { (1 + rng.next_u64() % 8) as f64 }).collect();
        for p in 8..=20 {
            let x: Vec<f64> = z.iter().map(|z| z + f64::from(1u32 << p)).collect();
            // Dense: an orthonormal basis, from year slopes about the mean of the year.
            let mut columns: Vec<Vec<f64>> = Vec::new();
            for t in 0..YEARS {
                let mean = (0..n).filter(|&i| year[i] == t).map(|i| z[i]).sum::<f64>() / (n / YEARS) as f64;
                columns.push((0..n).map(|i| f64::from(u8::from(year[i] == t))).collect());
                columns.push((0..n).map(|i| if year[i] == t { z[i] - mean } else { 0.0 }).collect());
            }
            columns.extend((0..FIRMS).map(|f| (0..n).map(|i| if firm[i] == f { x[i] } else { 0.0 }).collect::<Vec<f64>>()));
            let mut basis: Vec<Vec<f64>> = Vec::new();
            let take = |basis: &[Vec<f64>], v: &mut [f64]| {
                for _ in 0..3 {
                    for q in basis {
                        let by: f64 = q.iter().zip(&*v).map(|(q, v)| q * v).sum();
                        v.iter_mut().zip(q).for_each(|(v, q)| *v -= by * q);
                    }
                }
            };
            let size = |v: &[f64]| v.iter().map(|v| v * v).sum::<f64>().sqrt();
            for c in &columns {
                let mut v: Vec<f64> = c.iter().zip(&w).map(|(c, w)| c * w.sqrt()).collect();
                let whole = size(&v);
                take(&basis, &mut v);
                let left = size(&v);
                if left > 1e-10 * whole {
                    basis.push(v.iter().map(|v| v / left).collect());
                }
            }
            assert_eq!(basis.len(), 2 * YEARS + FIRMS - 1);
            let mut dense: Vec<f64> = y.iter().zip(&w).map(|(y, w)| y * w.sqrt()).collect();
            take(&basis, &mut dense);
            let codes = |c: &[usize]| c.iter().map(|&c| c as f64).collect::<Vec<f64>>();
            let d = Design { factors: vec![codes(&year), codes(&firm)], slopes: vec![x], terms: vec![t(0, true, &[0]), t(1, false, &[0])], w: None, seed: case };
            let ctx = Ctx::quiet(2);
            let s = Session::prepare_with(prep(&d), &ctx, AbsorberKind::Dense).unwrap();
            with_pool(2, |pool| {
                let mut fast = SlopeSolver::new(s.terms(), Some(&w), n, SolverConfig::default(), pool, &ctx).unwrap();
                let order = fast.row_order().to_vec();
                for tol in [1e-8, 1e-12] {
                    let mut rows: Vec<f64> = order.iter().map(|&i| y[i as usize]).collect();
                    fast.residualize(&mut rows, 1, &SolveOpts { tol, maxiter: 10_000, want_coefs: false }, None, pool, &ctx).unwrap();
                    let e = to_kept_order(&order, &rows);
                    let apart: Vec<f64> = (0..n).map(|i| e[i] * w[i].sqrt() - dense[i]).collect();
                    assert!(size(&apart) <= 1e-7 * size(&dense), "case {case} mean 2^{p} tolerance {tol:.0e}: off by {:.1e}", size(&apart) / size(&dense));
                }
            })
            .unwrap();
        }
    }
}

/// Few levels, which are factored all at once, a slope variable with a mean far above its variation, and weights that
/// change by many orders of magnitude, as in a check for separation. The solver goes on on the rows from the first
/// weights that need it, and there it once kept their factors.
#[test]
fn few_slopes_follow_the_weights() {
    for case in 0..8u64 {
        let mut rng = SplitMix64::new(8400 + case);
        let n = 6000;
        let codes = |rng: &mut SplitMix64, g: u64| (0..n).map(|_| (rng.next_u64() % g) as f64).collect::<Vec<f64>>();
        let (a, b, c) = (codes(&mut rng, 9), codes(&mut rng, 6), codes(&mut rng, 36));
        let shift = [0.0, 2f64.powi(12), 2f64.powi(20), 2f64.powi(26)][case as usize % 4];
        let x: Vec<f64> = c.iter().map(|c| shift + (7.0 * c).sin() + if case < 4 { 0.0 } else { 1e-3 * normal(&mut rng) }).collect();
        let d = Design { factors: vec![a, b, c], slopes: vec![x], terms: vec![t(0, true, &[]), t(1, false, &[0]), t(2, true, &[])], w: None, seed: case };
        let ctx = Ctx::quiet(2);
        let s = Session::prepare_with(prep(&d), &ctx, AbsorberKind::Dense).unwrap();
        assert_eq!(s.n(), n);
        let y: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        with_pool(2, |pool| {
            let mut kept = SlopeSolver::new(s.terms(), None, n, SolverConfig::default(), pool, &ctx).unwrap();
            let order = kept.row_order().to_vec();
            for step in 0..6 {
                let w: Vec<f64> = (0..n).map(|_| 10f64.powf(-(2 * step) as f64 * rng.next_f64())).collect();
                let mut fresh = SlopeSolver::new(s.terms(), Some(&w), n, SolverConfig::default(), pool, &ctx).unwrap();
                assert_eq!(fresh.row_order(), order);
                kept.set_weights(Some(&order.iter().map(|&i| w[i as usize]).collect::<Vec<_>>()), pool, &ctx).unwrap();
                let [(e, its), (truth, fresh_its)] = [&mut kept, &mut fresh].map(|solver| {
                    let mut rows: Vec<f64> = order.iter().map(|&i| y[i as usize]).collect();
                    let info = solver.residualize(&mut rows, 1, &SolveOpts { tol: 1e-10, maxiter: 10_000, want_coefs: false }, None, pool, &ctx).unwrap();
                    (to_kept_order(&order, &rows), info.iterations)
                });
                let size = |v: &mut dyn FnMut(usize) -> f64| (0..n).map(|i| w[i] * v(i).powi(2)).sum::<f64>().sqrt();
                let apart = size(&mut |i| e[i] - truth[i]) / size(&mut |i| truth[i]);
                assert!(apart <= 1e-7, "case {case} step {step}: {apart:.1e} apart");
                assert!(its <= 3 * fresh_its + 20, "case {case} step {step}: {its} iterations instead of {fresh_its}");
            }
        })
        .unwrap();
    }
}
