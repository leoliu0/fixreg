*! version 0.5.1  fixreg: post nonparametric bootstrap matrices, scalars and macros
* Usage (after -ereturn post-):
*   _rf_bs_post [, b_bs() bias() se() z0() reps() cin() cip() cib()
*                  mask() kfull(#) kall(#) repcons(0|1) strata()]
program _rf_bs_post, eclass
	version 16
	syntax [, b_bs(string) bias(string) se(string) z0(string) reps(string) ///
		cin(string) cip(string) cib(string) mask(string) ///
		kfull(integer 0) kall(integer 0) repcons(integer 0) strata(string) seed(string)]

	ereturn scalar bs_version = 2
	ereturn local vce "bootstrap"
	ereturn local vcetype "Bootstrap"
	ereturn local prefix "bootstrap"

	foreach s in N_reps N_misreps bs_seed level {
		capture confirm scalar __rf_`s'
		if (!_rc) {
			if (!missing(scalar(__rf_`s'))) ereturn scalar `s' = scalar(__rf_`s')
		}
	}
	if (`"`seed'"' != "") {
		ereturn local seed `"`seed'"'
	}
	else {
		capture confirm scalar __rf_bs_seed
		if (!_rc) {
			if (!missing(scalar(__rf_bs_seed))) {
				local bs_seed_str = strtrim(string(scalar(__rf_bs_seed), "%21.0f"))
				ereturn local seed `"`bs_seed_str'"'
			}
		}
	}
	capture confirm scalar __rf_N_strata
	if (!_rc) {
		if (!missing(scalar(__rf_N_strata))) {
			ereturn scalar N_strata = scalar(__rf_N_strata)
			if (`"`strata'"' != "") ereturn local strata `"`strata'"'
		}
	}

	if (`kfull' > 0 & `"`b_bs'"' != "") {
		mata: _rf_bs_expand("`b_bs'", "`bias'", "`se'", "`z0'", "`reps'", ///
			"`cin'", "`cip'", "`cib'", "`mask'", `kfull', `kall', `repcons')
		ereturn matrix b_bs = `b_bs'
		ereturn matrix bias = `bias'
		ereturn matrix se = `se'
		ereturn matrix z0 = `z0'
		ereturn matrix reps = `reps'
		ereturn matrix ci_normal = `cin'
		ereturn matrix ci_percentile = `cip'
		ereturn matrix ci_bc = `cib'
	}
end

version 16
mata:
void _rf_bs_expand(
	string scalar b_bs, string scalar bias, string scalar se,
	string scalar z0, string scalar reps, string scalar cin,
	string scalar cip, string scalar cib, string scalar mask,
	real scalar kfull, real scalar kall, real scalar repcons)
{
	real rowvector m, idx
	string matrix stripe, ciroots
	real matrix out

	stripe = st_matrixcolstripe("e(b)")
	ciroots = (J(2, 1, ""), ("ll" \ "ul"))

	if (kfull > kall) {
		if (repcons > 0 & mask == "") m = J(1, kfull, 1)
		else m = (strtoreal(tokens(mask)), J(1, repcons, 1))
		idx = selectindex(m)

		// Row vectors filled with 0 on omitted/base columns
		out = J(1, kfull, 0)
		if (kall > 0) out[idx] = st_matrix(b_bs)
		st_matrix(b_bs, out)

		out = J(1, kfull, 0)
		if (kall > 0) out[idx] = st_matrix(bias)
		st_matrix(bias, out)

		out = J(1, kfull, 0)
		if (kall > 0) out[idx] = st_matrix(se)
		st_matrix(se, out)

		out = J(1, kfull, 0)
		if (kall > 0) out[idx] = st_matrix(reps)
		st_matrix(reps, out)

		// z0 and CIs get missing (.) on omitted/base columns
		out = J(1, kfull, .)
		if (kall > 0) out[idx] = st_matrix(z0)
		st_matrix(z0, out)

		out = J(2, kfull, .)
		if (kall > 0) out[., idx] = st_matrix(cin)
		st_matrix(cin, out)

		out = J(2, kfull, .)
		if (kall > 0) out[., idx] = st_matrix(cip)
		st_matrix(cip, out)

		out = J(2, kfull, .)
		if (kall > 0) out[., idx] = st_matrix(cib)
		st_matrix(cib, out)
	}

	st_matrixcolstripe(b_bs, stripe)
	st_matrixcolstripe(bias, stripe)
	st_matrixcolstripe(se, stripe)
	st_matrixcolstripe(z0, stripe)
	st_matrixcolstripe(reps, stripe)
	st_matrixcolstripe(cin, stripe)
	st_matrixrowstripe(cin, ciroots)
	st_matrixcolstripe(cip, stripe)
	st_matrixrowstripe(cip, ciroots)
	st_matrixcolstripe(cib, stripe)
	st_matrixrowstripe(cib, ciroots)
}
end
