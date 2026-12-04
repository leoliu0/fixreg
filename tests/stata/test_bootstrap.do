* test_bootstrap.do -- Nonparametric pairs and cluster bootstrap tests for fixreg, fixppml, fixlogit
*
* Run from tests/stata: stata-mp -b do test_bootstrap.do
version 16
clear all
set more off
capture confirm file "../../stata/fixreg.ado"
if (!_rc) adopath ++ "`c(pwd)'/../../stata"
which fixreg
findfile fixreg.plugin
di as text "plugin: `r(fn)'"

capture program drop assert_close
program assert_close
	args label got want tol
	if (missing(`got') | missing(`want')) {
		di as err "FAIL `label': missing value (got=`got', want=`want')"
		exit 9
	}
	local diff = abs(`got' - `want')
	if (`diff' > `tol') {
		di as err "FAIL `label': got `got', want `want', diff `diff' > `tol'"
		exit 9
	}
end

capture program drop assert_mat_close
program assert_mat_close
	args label got want tol
	tempname mg mw
	matrix `mg' = `got'
	matrix `mw' = `want'
	local mr = rowsof(`mg')
	local mc = colsof(`mg')
	if (`mr' != rowsof(`mw') | `mc' != colsof(`mw')) {
		di as err "FAIL `label': shape mismatch (`mr'x`mc' vs `=rowsof(`mw')'x`=colsof(`mw')')"
		exit 9
	}
	local md = mreldif(`mg', `mw')
	if (`md' > `tol') {
		di as err "FAIL `label': mreldif `md' > `tol'"
		exit 9
	}
end

set obs 240
set seed 20261124
gen long obs_id = _n
gen int fe8 = mod((_n - 1) * 3 + floor((_n - 1) / 7), 8) + 1
gen int fe6 = mod((_n - 1) * 5 + floor((_n - 1) / 5) * 2, 6) + 1
gen int cl12 = mod(_n - 1, 12) + 1
gen int reg3 = mod(floor((_n - 1) / 80), 3) + 1
gen str4 cl_str = "c" + string(cl12)
gen int fac3 = mod(_n - 1, 3) + 1

gen double u_fe = 0.30 * sin(fe8 * 1.1) - 0.25 * cos(fe6 * 0.9)
gen double u_cl = 0.35 * sin(cl12 * 0.7) + 0.15 * cos(reg3 * 1.3)

gen double x1 = rnormal() + 0.2 * sin(fe6)
gen double x2 = rnormal() + 0.2 * cos(cl12)
gen double z1 = rnormal()
gen double z2 = rnormal()
gen double u_iv = rnormal() + 0.25 * u_cl
gen double e1 = 0.70 * z1 - 0.40 * z2 + 0.25 * x1 + 0.45 * u_iv + 0.35 * rnormal()

gen double y = 0.80 * x1 - 0.55 * x2 + 0.5 * (fac3 == 2) - 0.3 * (fac3 == 3) + 0.40 + u_fe + 0.35 * u_cl + rnormal()
gen double y_iv = 0.95 * e1 + 0.45 * x1 - 0.25 * x2 + 0.30 + u_fe + u_iv

gen double aw = 0.5 + 1.5 * runiform()
gen int fw = 1 + floor(runiform() * 3)
gen double offv = 0.10 * rnormal()

gen double lam_p = exp(min(2, max(-2, 0.25 + 0.35 * x1 - 0.20 * x2 + 0.25 * u_fe + offv)))
gen int y_pois = rpoisson(lam_p)
bysort fe8: egen double s_p1 = total(y_pois)
bysort fe6: egen double s_p2 = total(y_pois)
bysort fe8: replace y_pois = y_pois + 1 if _n == 1 & (s_p1 == 0 | s_p2 == 0)
drop s_p1 s_p2

gen double pr_l = invlogit(0.15 + 0.55 * x1 - 0.40 * x2 + 0.20 * u_fe)
gen byte y_logit = runiform() < pr_l
bysort fe8 (obs_id): replace y_logit = 1 - y_logit if _n == 1
bysort fe6 (obs_id): replace y_logit = 1 - y_logit if _n == 1
sort obs_id

* 1. OLS: unclustered pairs bootstrap + metadata + replay + estat bootstrap + level()
fixreg y x1 x2 i.fac3, absorb(fe8) vce(bootstrap, reps(25) seed(42))
assert "`e(vce)'" == "bootstrap"
assert "`e(vcetype)'" == "Bootstrap"
assert "`e(prefix)'" == "bootstrap"
assert "`e(chi2type)'" == "Wald"
assert "`e(estat_cmd)'" == "fixreg_estat"
assert "`e(seed)'" == "42"
assert e(bs_version) == 2
assert e(N_reps) == 25
assert e(bs_seed) == 42
assert e(level) == c(level)
assert missing(e(df_r))
assert !missing(e(chi2)) & !missing(e(p))
confirm matrix e(b_bs)
confirm matrix e(bias)
confirm matrix e(se)
confirm matrix e(z0)
confirm matrix e(reps)
confirm matrix e(ci_normal)
confirm matrix e(ci_percentile)
confirm matrix e(ci_bc)
* Verify base level stripe exists and SE matches diag(V)
local bcol : colnames e(b)
local rcol : colnames e(reps)
assert "`bcol'" == "`rcol'"
assert_close "ols se vs V[1,1]" `=el(e(se), 1, 1)' `=sqrt(el(e(V), 1, 1))' 1e-13
assert_close "ols base se == 0" `=el(e(se), 1, colnumb(e(se), "1b.fac3"))' 0 1e-15
assert missing(el(e(ci_bc), 1, colnumb(e(ci_bc), "1b.fac3")))
* Replay & estat bootstrap modes
fixreg
estat bootstrap
estat bootstrap, all
estat bootstrap, bc percentile normal

* 2. Outer level() vs vce(bootstrap, level()) and abbreviations (bs, boot)
fixreg y x1 x2, absorb(fe8) vce(bs cl12, reps(20) seed(42) level(90))
assert e(level) == 90
matrix define rtab = r(table)
assert r(level) == 90
tempname b1 V1
matrix `b1' = e(b)
matrix `V1' = e(V)

* Same specification via outer level(90) and cluster() option
fixreg y x1 x2, absorb(fe8) vce(boot, cluster(cl12) reps(20) seed(42)) level(90)
assert e(level) == 90
assert "`e(clustvar)'" == "cl12"
assert e(N_clust) == 12
assert_mat_close "cluster pos vs opt V" e(V) `V1' 1e-14

* 3. Thread determinism: threads(1) vs threads(4) on 2-way FE + slope + string/interaction cluster
fixreg y x1 x2, absorb(fe8 fe6##c.x1) vce(bootstrap cl_str#reg3, reps(20) seed(123) strata(reg3)) threads(1)
tempname V_t1 ci_t1
matrix `V_t1' = e(V)
matrix `ci_t1' = e(ci_bc)
assert e(N_strata) == 3
assert "`e(strata)'" == "reg3"
assert e(N_clust) > 12

fixreg y x1 x2, absorb(fe8 fe6##c.x1) vce(bootstrap cl_str#reg3, reps(20) seed(123) strata(reg3)) threads(4)
assert_mat_close "threads(1) vs threads(4) V" e(V) `V_t1' 1e-13
assert_mat_close "threads(1) vs threads(4) ci_bc" e(ci_bc) `ci_t1' 1e-13

* 4. noabsorb, noconstant, and intercept-only
fixreg y x1 x2, noabsorb vce(bootstrap, reps(20) seed(7) strata(reg3))
assert e(N_strata) == 3
assert "`e(vcetype)'" == "Bootstrap"
fixreg y x1 x2, noabsorb noconstant vce(bootstrap cl12, reps(20) seed(7))
assert colsof(e(b)) == 2 & colsof(e(ci_bc)) == 2
fixreg y, noabsorb vce(bootstrap, reps(20) seed(7))
assert colsof(e(b)) == 1 & colsof(e(ci_bc)) == 1
estat bootstrap, all

* 5. fweights (allowed clustered, r(101) unclustered) and aweights
fixreg y x1 x2 [fw=fw], absorb(fe8) vce(bootstrap cl12, reps(20) seed(42))
assert !missing(e(N))
fixreg y x1 x2 [aw=aw], absorb(fe8 fe6) vce(bootstrap, reps(20) seed(42))
estat bootstrap, normal
capture noisily fixreg y x1 x2 [fw=fw], absorb(fe8) vce(bootstrap, reps(20) seed(42))
assert _rc == 101

* 6. IV (with and without first)
fixreg y_iv x1 x2 (e1 = z1 z2), absorb(fe8) vce(bootstrap cl12, reps(20) seed(42) strata(reg3))
assert "`e(vce)'" == "bootstrap"
assert "`e(vcetype)'" == "Bootstrap"
assert "`e(prefix)'" == "bootstrap"
assert "`e(estat_cmd)'" == "fixreg_estat"
assert missing(e(df_r))
assert !missing(e(chi2)) & !missing(e(p))
assert e(N_strata) == 3
estat bootstrap, all
fixreg y_iv x1 x2 (e1 = z1 z2), absorb(fe8) vce(bootstrap, reps(20) seed(42)) first
assert "`e(vce)'" == "bootstrap"
assert colsof(e(b)) == 3

* 7. fixppml and fixlogit (including replay, estat bootstrap, and i.fac3 base expansion)
fixppml y_pois x1 x2 i.fac3, absorb(fe8) offset(offv) vce(bootstrap cl12, reps(20) seed(42))
assert "`e(vce)'" == "bootstrap"
assert "`e(vcetype)'" == "Bootstrap"
assert "`e(prefix)'" == "bootstrap"
local pbcol : colnames e(b)
local prcol : colnames e(reps)
assert "`pbcol'" == "`prcol'"
assert_close "fixppml base se == 0" `=el(e(se), 1, colnumb(e(se), "1b.fac3"))' 0 1e-15
assert missing(el(e(ci_bc), 1, colnumb(e(ci_bc), "1b.fac3")))
fixppml
fixppml, irr
estat bootstrap, all

fixlogit y_logit x1 x2 i.fac3, absorb(fe8) vce(bootstrap, reps(20) seed(42) strata(reg3))
assert "`e(vce)'" == "bootstrap"
assert "`e(vcetype)'" == "Bootstrap"
assert "`e(prefix)'" == "bootstrap"
assert e(N_strata) == 3
local lbcol : colnames e(b)
local lrcol : colnames e(reps)
assert "`lbcol'" == "`lrcol'"
assert_close "fixlogit base se == 0" `=el(e(se), 1, colnumb(e(se), "1b.fac3"))' 0 1e-15
fixlogit
fixlogit, or
estat bootstrap, all

* IV base-level expansion, multi-var strata(), large 64-bit seed string, level(99.9), nodots/dots, pweights, missing strata, N_misreps > 0, empty x
fixreg y_iv x1 i.fac3 (e1 = z1 z2), absorb(fe8) vce(bootstrap cl12, reps(20) seed(42))
local ibcol : colnames e(b)
local ircol : colnames e(reps)
assert "`ibcol'" == "`ircol'"
assert_close "iv base se == 0" `=el(e(se), 1, colnumb(e(se), "1b.fac3"))' 0 1e-15

fixreg y x1 x2, absorb(fe8) vce(bootstrap, strata(reg3 fac3) reps(15) seed(18014398509481984) level(99.9) nodots)
assert e(N_strata) == 9
assert "`e(seed)'" == "18014398509481984"
assert_close "level(99.9)" `=e(level)' 99.9 1e-12
tempname v_mult
matrix `v_mult' = e(V)

fixreg y x1 x2, absorb(fe8) vce(bootstrap, strata(reg3#fac3) reps(15) seed(18014398509481984) level(99.9) dots(10))
assert_mat_close "strata varlist == interaction" e(V) `v_mult' 1e-14

fixreg y x1 x2 [pw=aw], absorb(fe8) vce(bootstrap cl12, reps(15) seed(7))
assert !missing(e(N))

gen double st_na = reg3
replace st_na = . if obs_id <= 5
fixreg y x1 x2, absorb(fe8) vce(bootstrap, strata(st_na) reps(15) seed(7))
assert e(N) == 235

gen byte cl1_rare = (cl12 == 1)
fixreg y x1 cl1_rare, absorb(fe8) vce(bootstrap cl12, reps(30) seed(7))
assert e(N_misreps) > 0
assert e(N_reps) + e(N_misreps) == 30
estat bootstrap, all

fixreg y, absorb(fe8) nocons vce(bootstrap, reps(10) seed(7))
assert e(N_reps) == 0
assert "`e(seed)'" == "7"

* 8. Expected errors
fixreg y x1 x2, absorb(fe8) vce(bootstrap, reps(15) seed(7))
capture noisily estat bootstrap, bca
assert _rc == 198
capture noisily fixreg y x1 x2, absorb(fe8) vce(bootstrap cl12 fe6)
assert _rc == 198
capture noisily fixreg y x1 x2, absorb(fe8) vce(bootstrap, strata(reg3#))
assert _rc == 198
capture noisily fixreg y x1 x2, absorb(fe8) vce(bootstrap, reps(1))
assert _rc == 198
capture noisily fixreg y x1 x2, absorb(fe8) vce(bootstrap, reps(20) level(90)) level(95)
assert _rc == 198
capture noisily fixreg y x1 x2, absorb(fe8) vce(bootstrap) bw(2)
assert _rc == 198
capture noisily fixreg y x1 x2, absorb(fe8) vce(bootstrap cl12, reps(20)) wildboot(x1 = 0, reps(99))
assert _rc == 198
capture noisily fixppml y_pois x1 x2, absorb(fe8) vce(bootstrap) tagsep(sep_tmp)
assert _rc == 198
capture noisily fixlogit y_logit x1 x2, absorb(fe8) vce(bootstrap) ape
assert _rc == 198
gen int p_id = floor((obs_id - 1) / 10) + 1
gen int t_id = mod(obs_id - 1, 10) + 1
xtset p_id t_id
capture noisily fixlogit y_logit x1 x2, absorb(p_id t_id) vce(bootstrap) analytical
assert _rc == 198
xtset, clear

di as result "test_bootstrap.do PASSED"
