* test_edge.do -- edge cases, most of them met in real data: results that Stata, the solver or a
* cutoff could get wrong without an error.
*
* Run from tests/stata (needs fixreg.plugin): stata-mp -b do test_edge.do
version 16
clear all
set more off
capture confirm file "../../stata/fixreg.ado"
if (!_rc) adopath ++ "`c(pwd)'/../../stata"
which fixreg

* ---------------------------------------------------------------------------
* a variance matrix that is singular but for rounding, as with few clusters: Stata must not
* post zeros instead, whatever the order of the observations
* ---------------------------------------------------------------------------
set seed 3
set obs 400
gen id = mod(_n, 40)
gen g = mod(id, 2)
gen g3 = mod(id, 3)
gen double x1 = 10 + rnormal()
gen double x2 = x1 + 1e-3 * rnormal()
gen double x3 = x1 + x2 + 1e-3 * rnormal()
gen double z = x3 + rnormal()
gen double y = x1 + id / 9 + rnormal() * (1 + g)
gen cnt = rpoisson(exp((x1 - 10) / 5))
gen byte yes = runiform() < 0.5
gen double u = .
foreach c in "fixreg y x1 x2 x3" "fixreg y x1 x2 (x3 = z)" "fixppml cnt x1 x2 x3" "fixlogit yes x1 x2 x3" {
	foreach g in g g3 {
		forvalues r = 1/5 {
			quietly replace u = runiform()
			sort u
			quietly `c', absorb(id) vce(cluster `g') tol(1e-12)
			forvalues j = 1/3 {
				assert _se[x`j'] > 0 & _se[x`j'] < .
				if (`r' == 1) local s`j' = _se[x`j']
				assert reldif(_se[x`j'], `s`j'') < 1e-5
			}
		}
	}
}
di as result "few clusters passed"

* ---------------------------------------------------------------------------
* a single cluster: a variance of 0, as reghdfe
* ---------------------------------------------------------------------------
gen one = 1
fixreg y x1 x2, absorb(id) vce(cluster one)
assert _se[x1] == 0 & _se[x2] == 0 & e(N_clust) == 1
local b = _b[x1]
fixreg y x1 x2, absorb(id)
assert reldif(_b[x1], `b') < 1e-12
di as result "one cluster passed"

* ---------------------------------------------------------------------------
* endogenous regressor and instrument that the fixed effects explain: omitted, no error
* ---------------------------------------------------------------------------
gen double d = mod(id, 7)
gen double zd = mod(id, 5)
fixreg y (d = zd), absorb(id)
assert _b[d] == 0 & _se[d] == 0
fixreg y x1 (d = zd), absorb(id)
local b = _b[x1]
assert _b[d] == 0
fixreg y x1, absorb(id)
assert reldif(_b[x1], `b') < 1e-10
di as result "absorbed endogenous regressor passed"

* ---------------------------------------------------------------------------
* a regressor that differs from another one only where the fitted means are next to 0 is a
* combination of the others in the end, though not at the start: the model without it
* ---------------------------------------------------------------------------
forvalues seed = 1/3 {
	clear
	set seed `seed'
	set obs 1000
	gen id = mod(_n, 50)
	gen double x1 = rnormal()
	gen byte rare = id == 7
	gen double x2 = x1 + rare * rnormal()
	gen double y = rpoisson(exp(0.3 * x1 + id / 40)) + 0.1
	replace y = 1e-13 * exp(0.4 * x1 + rnormal()) if rare
	foreach v in "" "vce(cluster id)" {
		fixppml y x1 x2, absorb(id) `v'
		local b = _b[x1]
		local s = _se[x1]
		assert _b[x2] == 0 & _se[x2] == 0
		fixppml y x1, absorb(id) `v'
		assert reldif(_b[x1], `b') < 1e-7 & reldif(_se[x1], `s') < 1e-6
	}
}
di as result "late omission passed"

* ---------------------------------------------------------------------------
* logit standard errors do not depend on the tolerance, also with probabilities close to 0 and 1
* ---------------------------------------------------------------------------
foreach seed in 13 52 57 60 {
	clear
	set seed `seed'
	set obs 300
	gen id = ceil(_n / 10)
	gen double x1 = rnormal() * exp(rnormal())
	gen double x2 = rnormal() + 0.3 * x1
	gen byte y = 4 * x1 - 3 * x2 + mod(id, 9) - 4 + log(1 / runiform() - 1) > 0
	fixlogit y x1 x2, absorb(id)
	foreach x in x1 x2 {
		local b_`x' = _b[`x']
		local s_`x' = _se[`x']
	}
	fixlogit y x1 x2, absorb(id) tol(1e-12) itol(1e-13)
	foreach x in x1 x2 {
		assert reldif(_b[`x'], `b_`x'') < 1e-6 & reldif(_se[`x'], `s_`x'') < 5e-6
	}
}
di as result "logit standard errors passed"

* ---------------------------------------------------------------------------
* units: a regressor in dollars and one as a share, also in the wild bootstrap
* ---------------------------------------------------------------------------
clear
set seed 7
set obs 3000
gen id = mod(_n, 60)
gen double x1 = rnormal() + id / 20
gen double x2 = rnormal() + 0.5 * x1
gen double z1 = rnormal()
gen double z2 = rnormal()
gen double e = rnormal()
gen double x3 = 0.5 * z1 + 0.4 * z2 + 0.2 * x1 + e
gen double y = 0.02 * x1 - 0.3 * x2 + 0.5 * x3 + id / 30 + e + rnormal()
gen cnt = rpoisson(exp(0.1 * x1 - 0.2 * x2 + 0.1 * x3 + id / 60))
gen byte yes = 0.1 * x1 - 0.2 * x2 + id / 60 - 0.5 > log(1 / runiform() - 1)
gen double X1 = x1 * 1e6
gen double X2 = x2 * 1e-6
gen double X3 = x3 * 1e4
gen double Z1 = z1 * 1e7
gen double Z2 = z2 * 1e-5
foreach c in "fixreg y X1 X2 X3" "fixreg y X1 X2 (X3 = Z1 Z2)" "fixppml cnt X1 X2 X3" "fixlogit yes X1 X2 X3" {
	quietly `c', absorb(id) vce(cluster id) wildboot(X2, reps(99))
	local p = e(wb_p)
	local t = e(wb_stat)
	local s = _se[X2] * 1e-6
	local small = strlower("`c'")
	quietly `small', absorb(id) vce(cluster id) wildboot(x2, reps(99))
	assert `t' < . & reldif(e(wb_stat), `t') < 1e-6 & reldif(e(wb_p), `p') < 1e-6 & reldif(_se[x2], `s') < 1e-6
}
di as result "units passed"

* ---------------------------------------------------------------------------
* nearly collinear regressors far from 0: those of the model in x1 and the difference
* ---------------------------------------------------------------------------
clear
set seed 12
set obs 2000
gen id = mod(_n, 50)
gen t = ceil(_n / 50)
xtset id t
gen double x1 = 1000 + rnormal()
gen double d = rnormal()
gen double z = 100 + rnormal()
gen double x3 = z + rnormal()
gen double y = x1 + 0.3 * d + 0.5 * x3 + id / 10 + rnormal() * (1 + (d > 0))
gen double near = x1 + 1e-4 * d
foreach o in "absorb(id)" "absorb(id) vce(robust)" "absorb(id t) vce(cluster id)" "absorb(id) vce(cluster t)" "absorb(id t) vce(cluster id t)" ///
	"noabsorb vce(robust)" "noabsorb vce(cluster id)" "absorb(id) vce(hc3)" "absorb(id t) vce(dkraay 3)" {
	foreach x in "x3" "(x3 = z)" {
		if ("`x'" == "(x3 = z)" & regexm("`o'", "hc3|dkraay")) continue
		quietly fixreg y x1 d `x', `o' tol(1e-12)
		local b = _b[d] * 1e4
		local s = _se[d] * 1e4
		local b3 = _b[x3]
		local s3 = _se[x3]
		local F = e(F)
		quietly fixreg y x1 near `x', `o' tol(1e-12)
		assert abs(_b[near] - `b') < 1e-6 * `s' & reldif(_se[near], `s') < 1e-6
		assert abs(_b[x3] - `b3') < 1e-6 * `s3' & reldif(_se[x3], `s3') < 1e-6
		assert reldif(e(F), `F') < 1e-5
	}
}
* ... and with units so different that the variation of near, besides x1, is 1e-13 of that of x1
gen double big = x1 * 2^30
foreach o in "absorb(id)" "absorb(id) vce(robust)" "noabsorb vce(cluster id)" {
	quietly fixreg y x1 d x3, `o' tol(1e-12)
	local b = _b[d] * 1e4
	local s = _se[d] * 1e4
	quietly fixreg y big near x3, `o' tol(1e-12)
	assert abs(_b[near] - `b') < 1e-6 * `s' & reldif(_se[near], `s') < 1e-6
}
di as result "near collinearity passed"

* ---------------------------------------------------------------------------
* separated observations: a regressor that differs from 0 only where the outcome is 0, by 1e-10 to
* 100. Those with small values hardly moved during the fit, which then went on without end
* ---------------------------------------------------------------------------
clear
set seed 13
set obs 2000
gen id = mod(_n, 50)
gen t = ceil(_n / 50)
gen double x1 = rnormal()
gen double d = rnormal()
gen double cnt = cond(runiform() < 0.5, 0, exp(x1 / 2 + rnormal()))
gen byte sep = cnt == 0 & runiform() < 0.05
gen double only0 = cond(sep, 10^(-10 + 12 * runiform()), 0)
quietly count if sep
local nsep = r(N)
quietly fixppml cnt x1 d if !sep, absorb(id t) vce(robust) tol(1e-10)
local n = e(N)
foreach v in x1 d {
	local b_`v' = _b[`v']
	local s_`v' = _se[`v']
}
quietly fixppml cnt x1 d only0, absorb(id t) vce(robust) tol(1e-10) maxiter(1000)
assert e(N) == `n' & e(num_separated) == `nsep' & _b[only0] == 0 & _se[only0] == 0
foreach v in x1 d {
	assert abs(_b[`v'] - `b_`v'') < 1e-6 * `s_`v'' & reldif(_se[`v'], `s_`v'') < 1e-6
}
di as result "separated by values of any size passed"

* ---------------------------------------------------------------------------
* slopes of variables whose values are large next to their variation, or nearly collinear (a calendar
* year, its square and its cube): the same model as in variables without these difficulties
* ---------------------------------------------------------------------------
clear
set seed 7
set obs 1800
gen firm = mod(_n, 60)
gen t = 1990 + floor((_n - 1) / 60)
gen g = mod(firm, 6)
gen wt = 1 + g
gen double u = (t - 2004.5) / 15
gen double u2 = u^2
gen double u3 = u^3
gen double t2 = t^2
gen double t3 = t^3
gen double z = rnormal() + firm / 30
gen double far = z + 2^20
gen double big = z * 2^30
gen double x1 = rnormal() + mod(firm, 5) * u2 + mod(firm, 4) * u3 + 0.3 * z * mod(firm, 3)
gen double x2 = rnormal() + 0.3 * z
gen double iv = x1 + rnormal()
gen double y = 0.1 * x1 + x2 + mod(firm, 5) * u2 + mod(firm, 3) * z + firm / 9 + rnormal()
gen cnt = rpoisson(exp(0.05 * x1 + 0.1 * x2 + mod(firm, 3) * z / 5))
gen byte d = runiform() < invlogit(0.3 * x1 - 0.2 * x2 + z / 3)
local good1 "firm##c.z t"
local hard1 "firm##c.far t"
local good2 "firm##c.z t##c.z"
local hard2 "firm##c.far t##c.far"
local good3 "firm##c.z"
local hard3 "firm firm#c.far"
local good4 "firm t#c.z"
local hard4 "firm t#c.big"
local good5 "firm g##c.(u u2)"
local hard5 "firm g##c.(t2 t)"
local good6 "firm##c.(u u2 u3)"
local hard6 "firm##c.(t t2 t3)"
local good7 "firm g##c.(u u2 u3)"
local hard7 "firm g##c.(t3 t t2)"
forvalues i = 1/7 {
	foreach c in "fixreg y x1 x2, vce(robust)" "fixreg y x1 x2 [aw=wt], vce(cluster g)" "fixreg y (x1 = iv) x2, vce(robust)" ///
		"fixreg y x1 x2, vce(hc3)" "fixppml cnt x1 x2, vce(robust)" "fixlogit d x1 x2, vce(cluster firm)" ///
		"fixreg y x1 x2, vce(cluster g) wildboot(x1, reps(99) seed(3))" {
		quietly `c' absorb(`good`i'') tol(1e-12)
		foreach v in x1 x2 {
			local b_`v' = _b[`v']
			local s_`v' = _se[`v']
		}
		local n = e(N)
		local df = e(df_a)
		if (strpos("`c'", "wildboot")) {
			local p = e(wb_p)
			local lo = e(wb_ci_lo)
		}
		quietly `c' absorb(`hard`i'') tol(1e-12)
		assert e(N) == `n' & e(df_a) == `df'
		foreach v in x1 x2 {
			assert abs(_b[`v'] - `b_`v'') < 1e-7 * `s_`v'' & reldif(_se[`v'], `s_`v'') < 1e-7
		}
		if (strpos("`c'", "wildboot")) assert e(wb_p) == `p' & reldif(e(wb_ci_lo), `lo') < 1e-5
	}
}
* saved slopes are those of the variables themselves
quietly fixreg y x1 x2, absorb(a = firm##c.z, savefe) tol(1e-12)
quietly fixreg y x1 x2, absorb(b = firm##c.far, savefe) resid(e) tol(1e-12)
ds a* b*
assert reldif(aSlope1, bSlope1) < 1e-7
assert reldif(a - bSlope1 * 2^20, b) < 1e-7
assert abs(y - _b[_cons] - _b[x1] * x1 - _b[x2] * x2 - b - bSlope1 * far - e) < 1e-6
* one direction of these slopes is redundant, and its rows are only rounding errors. Steps along it once took a
* part of the residuals that is not in the fixed effects. The dummies are those of the same model
forvalues p = 8(2)18 {
	gen double shifted = z + 2^`p'
	gen double scaled = shifted / 2^`p'
	foreach w in "" "[aw=wt]" {
		quietly regress y x1 x2 i.t i.t#c.z ibn.firm#c.scaled `w'
		foreach v in x1 x2 {
			local b_`v' = _b[`v']
			local s_`v' = _se[`v'] * sqrt(e(df_r))
		}
		quietly fixreg y x1 x2 `w', absorb(t##c.shifted firm#c.shifted) tol(1e-12)
		foreach v in x1 x2 {
			assert abs(_b[`v'] - `b_`v'') < 1e-7 * _se[`v'] & reldif(_se[`v'] * sqrt(e(df_r)), `s_`v'') < 1e-7
		}
	}
	drop shifted scaled
}
* slopes without intercepts of a variable that hardly varies next to its mean cannot be computed
gen double farther = z + 2^40
rcof "fixreg y x1 x2, absorb(firm t#c.farther)" == 198
di as result "slope variables passed"

* ---------------------------------------------------------------------------
* variables with a mean of a million times their variation (a date-time, a long identifier): the
* estimates of the variables without it. Those that the fixed effects explain are omitted at every
* mean, also if stored in single precision
* ---------------------------------------------------------------------------
clear
set seed 11
set obs 2000
gen int firm = ceil(runiform() * 150)
gen byte year = ceil(runiform() * 12)
gen byte g = mod(firm, 20)
foreach v in x z e o i {
	gen double `v' = round(rnormal() + cond("`v'" == "x", firm / 80, 0), 2^-20)
}
gen double n = round(x * 0.3 + i + e + rnormal(), 2^-20)
gen double y = round(0.5 * x - z + 0.2 * n + firm / 50 + e, 2^-20)
gen long cnt = rpoisson(exp(0.3 * x - 0.2 * z + year / 20))
gen byte yes = runiform() < invlogit(0.5 * x - 0.3 * z)
gen double wt = 0.5 + runiform()
foreach v in x z n i y {
	gen double f`v' = `v' + 2^20 * cond("`v'" == "z", -3, 1)
}
local jobs 0
foreach a in "noabsorb" "absorb(firm)" "absorb(firm year)" "absorb(firm##c.z year)" {
	local z = cond(strpos("`a'", "c.z"), "", "z")
	local fz = cond("`z'" == "", "", "fz")
	foreach o in "" "vce(robust)" "vce(cluster g)" "vce(cluster firm year)" "vce(jackknife, cluster(g))" "vce(bootstrap, cluster(g) reps(20) seed(3))" {
		foreach w in "" "[pw=wt]" {
			foreach c in "fixreg y x `z'|fixreg fy fx `fz'" "fixreg y x `z' (n = i)|fixreg fy fx `fz' (fn = fi)" "fixppml cnt x `z'|fixppml cnt fx `fz'" "fixlogit yes x `z'|fixlogit yes fx `fz'" {
				gettoken near far : c, parse("|")
				local far = substr("`far'", 2, .)
				local tol = cond(strpos("`near'", "fixreg"), "tol(1e-11)", "tol(1e-11) itol(1e-12)")
				capture quietly `near' `w', `a' `o' `tol'
				if (_rc == 198 | _rc == 101) continue
				assert _rc == 0
				local ++jobs
				local sx = _se[x]
				local bx = _b[x]
				local bn = cond(strpos("`near'", "="), "_b[n]", "0")
				local bn = `bn'
				local bz = 0
				if ("`z'" != "") local bz = _b[z]
				capture local b0 = _b[_cons]
				local cons = !_rc
				local n0 = e(N)
				quietly `far' `w', `a' `o' `tol'
				assert e(N) == `n0'
				assert abs(_b[fx] - `bx') < 1e-6 * `sx'
				if (!strpos("`o'", "firm year")) assert reldif(_se[fx], `sx') < 1e-6
				if (strpos("`near'", "=")) assert abs(_b[fn] - `bn') < 1e-6 * _se[fn]
				if (`cons') {
					local move = 2^20 * (cond(strpos("`near'", "fixreg"), 1, 0) - `bx' - `bn' + 3 * `bz')
					assert abs(_b[_cons] - `b0' - `move') < 1e-6 * _se[_cons]
				}
			}
		}
	}
}
display "`jobs' models"
assert `jobs' > 150

bysort firm: gen double u = rnormal() if _n == 1
bysort firm: replace u = u[1]
bysort year: gen double v = rnormal() if _n == 1
bysort year: replace v = v[1]
foreach m in 0 1 1e3 1e6 1e9 {
	foreach type in float double {
		if ("`type'" == "float" & `m' == 1e9) continue
		capture drop w1 w2
		gen `type' w1 = `m' + u
		gen `type' w2 = `m' + u + v
		foreach t in 1e-4 1e-8 1e-11 {
			foreach w in "" "[pw=wt]" {
				foreach c in "fixreg y" "fixppml cnt" "fixlogit yes" {
					quietly `c' x w1 `w', absorb(firm) tol(`t')
					assert _b[w1] == 0 & _se[w1] == 0
					quietly `c' x w2 `w', absorb(firm year) tol(`t')
					assert _b[w2] == 0 & _se[w2] == 0
				}
			}
		}
	}
}
di as result "large means passed"

* ---------------------------------------------------------------------------
* r(table) of a quiet command, also without e(df_r)
* ---------------------------------------------------------------------------
foreach o in "" "vce(robust)" "vce(cluster g)" "vce(bootstrap, reps(20) seed(3))" "vce(bootstrap, cluster(g) reps(20) seed(3))" {
	foreach c in "fixreg y x z" "fixreg y x (n = i)" "fixppml cnt x z" "fixlogit yes x z" {
		foreach a in "noabsorb" "absorb(firm)" {
			quietly `c', `a' `o'
			matrix quiet = r(table)
			`c', `a' `o'
			assert mreldif(quiet, r(table)) < 1e-12
		}
	}
}
di as result "tables of quiet commands passed"

* ---------------------------------------------------------------------------
* a logit that predicts every outcome perfectly has no estimates: fixlogit stops or says so
* ---------------------------------------------------------------------------
preserve
clear
set obs 400
gen int g = 1 + mod(_n, 8)
gen double x = _n + g / 10
gen byte yes = _n > 200
gen byte near = cond(_n == 150, 1, yes)
tempfile log
foreach y in yes near {
	quietly log using `log', text replace name(perfect)
	capture noisily fixlogit `y' x, absorb(g)
	local rc = _rc
	quietly log close perfect
	mata: st_local("warned", strofreal(any(strpos(cat(st_local("log")), "complete separation"))))
	assert cond("`y'" == "yes", `rc' == 430 | `rc' == 0 & `warned', `rc' == 0 & !`warned')
}
restore
di as result "perfect prediction passed"

* ---------------------------------------------------------------------------
* a slope without an intercept predicts perfectly only where all its values have one sign: as in logit
* ---------------------------------------------------------------------------
preserve
clear
set seed 4
set obs 1200
gen int g = 1 + mod(_n, 12)
gen byte t = 1 + mod(floor(_n / 12), 5)
gen double x = rnormal() + g / 9
gen double s = rnormal()
gen byte yes = runiform() < invlogit(0.4 * x + 0.3 * s * (g > 6) + t / 9)
* one outcome with values of both signs, and with values of one sign or 0
replace yes = 0 if g == 3
replace yes = 1 if g == 5
replace s = cond(mod(_n, 5), abs(s), 0) if g == 5
replace yes = 0 if g == 8
replace s = -abs(s) if g == 8
foreach v in robust "cluster g" {
	logit yes x i.t ibn.g#c.s, vce(`v') tolerance(1e-10) ltolerance(1e-12) nrtolerance(1e-12)
	local N = e(N)
	local b = _b[x]
	local se = _se[x]
	fixlogit yes x, absorb(t g#c.s) vce(`v') tolerance(1e-11)
	assert e(N) == `N' & `N' < 1200
	assert reldif(_b[x], `b') < 1e-7
	assert reldif(_se[x], `se') < 1e-6
	quietly count if e(sample) & inlist(g, 3, 5)
	assert r(N) == 120
}
restore
di as result "perfect prediction by slopes passed"

* ---------------------------------------------------------------------------
* regressors that are the same number in the separated observations, but for these not collinear: the
* estimates of the sample without these observations
* ---------------------------------------------------------------------------
preserve
clear
set seed 7
set obs 2000
gen int id = ceil(_n / 10)
gen double x1 = rnormal()
gen byte sep = mod(_n, 50) == 0
gen double x2 = x1 + 1e-4 * rnormal()
replace x1 = 1e4 * (1 + runiform()) if sep
replace x2 = x1 if sep
gen y = cond(sep, 0, rpoisson(exp(0.3 * x1)))
foreach v in robust "cluster id" {
	fixppml y x1 x2 if !sep, absorb(id) vce(`v')
	local N = e(N)
	foreach x in x1 x2 {
		local b`x' = _b[`x']
		local se`x' = _se[`x']
		assert `se`x'' > 0
	}
	fixppml y x1 x2 sep, absorb(id) vce(`v')
	assert e(N) == `N' & e(num_separated) == 40
	foreach x in x1 x2 {
		assert abs(_b[`x'] - `b`x'') < 1e-5 * `se`x''
		assert reldif(_se[`x'], `se`x'') < 1e-6
	}
	assert _se[sep] == 0
}
restore
di as result "regressors equal in separated observations passed"

* ---------------------------------------------------------------------------
* a difference that is 0 but for rounding errors is omitted, as in reghdfe and ppmlhdfe
* ---------------------------------------------------------------------------
preserve
clear
set seed 11
set obs 3000
gen int id = ceil(_n / 10)
gen double x = rnormal()
gen double z = x + rnormal()
gen double noise = cond(mod(_n, 20) == 0, 1e-17 * rnormal(), 0)
gen y = rpoisson(exp(0.3 * x))
gen byte d = runiform() < invlogit(0.3 * x)
foreach m in "fixreg y x" "fixppml y x" "fixlogit d x" "fixreg y (x = z)" {
	foreach fe in "absorb(id)" noabsorb {
		`m', `fe' vce(cluster id)
		local b = _b[x]
		local se = _se[x]
		`m' noise, `fe' vce(cluster id)
		assert _b[noise] == 0 & _se[noise] == 0
		assert reldif(_b[x], `b') < 1e-9 & reldif(_se[x], `se') < 1e-9
	}
}
restore
di as result "rounding errors as a regressor passed"

di as result "test_edge passed"
