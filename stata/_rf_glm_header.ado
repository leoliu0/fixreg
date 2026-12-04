*! version 0.5.1  fixreg: header of fixppml and fixlogit results
*! fixppml layout from ppmlhdfe_header.ado of ppmlhdfe 2.3.3 (MIT, (c) Sergio Correia, Paulo Guimaraes, Thomas Zylkin)
program _rf_glm_header
	version 16

/*--+----1----+----2----+----3----+----4----+----5----+----6----+----7----+---
e(title)                                          No. of obs     = ###########
e(title2)                                         Residual df    = ###########
e(title3)                                         Wald chi2(#)   = ###########
Deviance             = ###########                Prob > chi2    = ###########
Log pseudolikelihood = ###########                Pseudo R2      = ###########

Number of clusters (#)    = ######
----+----1----+----2----+----3----+----4----+----5----+----6----+----7----+--*/

	if ("`e(cmd)'" == "fixppml") {
		di as text ""
		di as text "`e(title)'" _c
		di as text _col(51) "No. of obs" _col(67) "=" _c
		di as text _col(69) as res %10.0gc e(N)

		di as text "`e(title2)'" _c
		di as text _col(51) "Residual df" _col(67) "=" _c
		di as text _col(69) as res %10.0gc e(df)

		di as text "`e(title3)'" _c
		di as text _col(51) "Wald chi2(" as res e(df_m) as text ")" _col(67) "=" _c
		di as text _col(69) as res %10.2f e(chi2)

		di as text "Deviance" _col(22) "=" _c
		di as text _col(24) as res %12.0g e(deviance) _c
		di as text _col(51) "Prob > chi2" _col(67) "=" _c
		di as text _col(69) as res %10.4f chi2tail(e(df_m), e(chi2))

		di as text "Log pseudolikelihood =" _c
		di as text _col(24) as res %12.0g e(ll) _c
		di as text _col(51) "Pseudo R2" _col(67) "=" _c
		di as text _col(69) as res %10.4f e(r2_p)
	}
	else {
		* fixlogit: the layout of Stata's logit header plus the absorbed groups; with a bias
		* correction or APEs, logitfe's title block first (logitfe.ado lines 2398-2406)
		local llname = cond("`e(vcetype)'" == "Robust", "Log pseudolikelihood", "Log likelihood")
		if (`"`e(bctitle)'"' != "") {
			di as text ""
			di as text `"`e(bctitle)'"'
			di as text `"`e(bctitle1)'"'
			di as text `"`e(bctitle2)'"'
			di as text "{hline `=length(`"`e(bctitle2)'"')'}"
			if (`"`e(bctitle3)'"' != "") di as text `"`e(bctitle3)'"'
			if ("`e(id)'" != "") di as text "ID variable    = " as res "`e(id)'"
			if ("`e(time)'" != "") di as text "Time variable  = " as res "`e(time)'"
		}
		di as text ""
		di as text "`e(title)'" _c
		di as text _col(51) "Number of obs" _col(67) "=" _c
		di as text _col(69) as res %10.0gc e(N)

		di as text "`e(title2)'" _c
		di as text _col(51) "Wald chi2(" as res e(df_m) as text ")" _col(67) "=" _c
		di as text _col(69) as res %10.2f e(chi2)

		di as text "`e(title3)'" _c
		di as text _col(51) "Prob > chi2" _col(67) "=" _c
		di as text _col(69) as res %10.4f chi2tail(e(df_m), e(chi2))

		di as text "`llname' = " as res %12.0g e(ll) _c
		di as text _col(51) "Pseudo R2" _col(67) "=" _c
		di as text _col(69) as res %10.4f e(r2_p)
	}

	local N_clustervars = e(N_clustervars)
	if (`N_clustervars' == .) local N_clustervars 0
	* fixreg: the second title line of dkraay/conley, kernel lines, and bootstrap replications/strata
	local extra = (`"`e(title4)'"' != "" | "`e(kernel)'" != "" | inlist("`e(vce)'", "dkraay", "conley", "bootstrap"))
	if (`N_clustervars' > 0 | `extra') di as text ""
	if (`"`e(title4)'"' != "") di as text `"`e(title4)'"'
	forval i = 1/`N_clustervars' {
		local cluster "`e(clustvar`i')'"
		local num = "`e(N_clust`i')'"
		di as text "Number of clusters (" as res "`cluster'" as text ")" _col(29) as text "=" _c
		di as text _col(31) as res %10.0fc `num'
	}
	if ("`e(vce)'" == "bootstrap") {
		if (!missing(e(N_strata))) {
			di as text "Number of strata (" as res "`e(strata)'" as text ")" _col(29) as text "=" _c
			di as text _col(31) as res %10.0fc e(N_strata)
		}
		if (!missing(e(N_reps))) {
			di as text "Replications" _col(29) "=" _col(31) as res %10.0fc e(N_reps)
		}
	}
	if ("`e(vce)'" == "dkraay" & e(dkraay_bw) < .) {
		di as text "DK Bandwidth" _col(29) "=" _col(31) as res %10.0fc e(dkraay_bw)
	}
	if ("`e(vce)'" == "conley" & e(conley_cutoff) < .) {
		di as text "Conley cutoff (km)" _col(29) "=" _col(31) as res %10.0g e(conley_cutoff)
	}
	if ("`e(kernel)'" != "") {
		if (`"`e(hacsubtitleV2)'"' != "") di as text `"`e(hacsubtitleV2)'"'
		di as text "  kernel=`e(kernel)'; bandwidth=" `e(bw)'
		if ("`e(bwchoice)'" != "") di as text "  `e(bwchoice)'"
		di as text "  time variable (t):  " as res e(tvar)
		if ("`e(ivar)'" != "") di as text "  group variable (i): " as res e(ivar)
	}
end
