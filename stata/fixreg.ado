*! version 0.6.4  fixreg: fast linear regression with high-dimensional fixed effects (Rust plugin)
*! Syntax, defaults, messages, display and e() mirror reghdfe 6.13.1 (Sergio Correia).
program define fixreg, eclass
	version 16
	if replay() {
		if (`"`e(cmd)'"' != "fixreg") error 301
		Replay `0'
		exit
	}
	local _rf_fast_clean 0
	local _rf_clean_cl 0
	capture noisily Estimate `0'
	local rc = _rc
	if (!`_rf_fast_clean' | `rc') Cleanup
	else {
		scalar drop __rf_N __rf_N_full __rf_num_singletons __rf_num_fe_separated __rf_neg_y ///
			__rf_rank __rf_df_r __rf_df_m __rf_tss __rf_tss_within __rf_rss __rf_mss __rf_rmse ///
			__rf_F __rf_ll __rf_ll_0 __rf_r2 __rf_r2_within __rf_r2_a __rf_r2_a_within ///
			__rf_sumweights __rf_ic __rf_converged __rf_report_constant ///
			__rf_df_a __rf_df_a_initial __rf_df_a_redundant __rf_df_a_nested __rf_y_absorbed
		if (`_rf_clean_cl') scalar drop __rf_N_clust __rf_N_clustervars __rf_N_clust1
	}
	exit `rc'
end


program Cleanup
	* Drop the __rf_* scalars written by the plugin
	mata: st_local("rf_scalars", invtokens(st_dir("global", "numscalar", "__rf_*")'))
	if (`"`rf_scalars'"' != "") scalar drop `rf_scalars'
end


program Replay, rclass
	syntax [, noHEader noTABle noFOOTnote FIRST FFIRST NOOMIT *]
	if (`"`options'"' != "") {
		_get_diopts options, `options'
	}
	if (!c(noisily)) {
		* Output is suppressed (quietly): skip the display work, but leave r(table) and r(level)
		* exactly as _coef_table would.
		if ("`table'" == "") {
			QuietTable, `noomit' `options'
			return add
		}
		exit
	}
	if ("`e(model)'" == "iv") {
		ReplayIV, `header' `table' `footnote' `first' `ffirst' `options'
		return add
		exit
	}
	if ("`e(model)'" == "first") {
		ReplayFirst, `options'
		return add
		exit
	}
	if ("`first'`ffirst'" != "") {
		di as err "options first and ffirst require instrumental variables"
		exit 198
	}
	if ("`header'" == "") _rf_header
	if ("`header'" == "" & "`table'" == "") di ""
	if ("`table'" == "") _coef_table, `options'
	return add // adds r(level), r(table), etc.
	if ("`footnote'" == "") _rf_footnote
	ExactFitNote
	if ("`table'" == "" & `"`e(wb_method)'"' != "") _rf_wb_table
end


* A note (display only; reghdfe prints nothing) when the residual sum of squares is zero up to
* rounding: the standard errors are then rounding noise. The bound 1e-20 * tss is far below the
* residual SS of any non-degenerate model (residual sd below 1e-10 of the dependent variable's)
* and above the rounding level of an exact fit computed in double precision.
program ExactFitNote
	if (missing(e(rss)) | missing(e(tss))) exit
	if (!(e(tss) > 0) | e(rss) > 1e-20 * e(tss)) exit
	local ratio = strtrim(string(e(rss) / e(tss), "%9.1e"))
	di as text "note: exact fit (rss/tss = `ratio'); standard errors are not meaningful"
end


* r(table) and r(level) of _coef_table, computed without formatting any output
program QuietTable, rclass
	syntax [, Level(cilevel) NOOMIT *]
	capture confirm matrix e(b)
	if (_rc) exit
	tempname T
	if ("`noomit'" == "") {
		_ms_omit_info e(b)
	}
	mata: _rf_rtable("`T'", `level', `=("`noomit'" != "")')
	return scalar level = `level'
	return matrix table = `T'
end


program Estimate, eclass
	local rf_version 0.6.4
	local cmdline `"fixreg `0'"'

// --------------------------------------------------------------------------
// Syntax
// --------------------------------------------------------------------------
	#delimit ;
	syntax anything(id="varlist" equalok) [if] [in] [fw aw pw/] [,
		Absorb(string) NOAbsorb
		VCE(string) CLuster(string)
		BW(string) kernel(string) kiefer dkraay(integer 0) psd0 psda
		RESiduals(name) RESiduals2
		TOLerance(real 1e-8) ITERate(integer 16000)
		KEEPSINgletons noCONstant
		DOFadjustments(string) GROUPVar(name)
		THReads(integer 0) Verbose(integer 0) SERIALio noWARN
		FIRST FFIRST LIML GMM2s CUE FULLer(string) Kclass(string)
		noHEader noTABle noFOOTnote
		TEChnique(string) TRAnsform(string) ACCELeration(string) POOLsize(string)
		PREConditioner(string) COMPACT
		Individual_id(string) Group_id(string) AGgregation(string)
		ABSORBER(string)
		WILDboot(string asis)
		* ] ;
	#delimit cr
	* absorber(fast|dense) is an undocumented debugging option (dense = explicit-dummy reference)

// --------------------------------------------------------------------------
// Validate options
// --------------------------------------------------------------------------
	foreach opt in individual_id group_id aggregation {
		if (`"``opt''"' != "") {
			local optname = cond("`opt'" == "aggregation", "aggregation", subinstr("`opt'", "_id", "", 1))
			di as err "fixreg: `optname'() not supported"
			exit 198
		}
	}
	foreach opt in technique transform acceleration poolsize preconditioner {
		if (`"``opt''"' != "") di as text "(fixreg: option `opt'() ignored)"
	}
	if ("`compact'" != "") di as text "(fixreg: option compact ignored)"

	local raw_diopts `"`options'"'
	if (strtrim(`"`options'"') != "") {
		_get_diopts diopts options, `options'
		if (`"`options'"' != "") {
			di as err `"option `options' not allowed"'
			exit 198
		}
	}
	else {
		local diopts
	}
	if ("`noabsorb'" != "" & `"`absorb'"' != "") {
		di as err "options absorb() and noabsorb are mutually exclusive"
		exit 198
	}
	if (`tolerance' <= 0 | `tolerance' >= 1) {
		di as err "tolerance() must be in (0, 1)"
		exit 198
	}
	if (`iterate' < 1) {
		di as err "iterate() must be a positive integer"
		exit 198
	}
	if (`threads' < 0) {
		di as err "threads() must be a nonnegative integer"
		exit 198
	}
	if (`"`absorber'"' != "" & !inlist(`"`absorber'"', "fast", "dense")) {
		di as err "absorber() must be fast or dense"
		exit 198
	}
	local drop_singletons = ("`keepsingletons'" == "")
	local plugin_verbose = max(0, min(`verbose', 2))

// --------------------------------------------------------------------------
// Model dispatch
// --------------------------------------------------------------------------
	* Instrumental-variable syntax: depvar [exog] (endog = inst) [exog]
	if ("`liml'`gmm2s'`cue'" != "" | `"`fuller'`kclass'"' != "") {
		di as err "fixreg: only 2SLS is supported"
		exit 198
	}
	local model ols
	local endogvars
	local instvars
	if (strpos(`"`anything'"', "(") | strpos(`"`anything'"', "=")) {
		local model iv
		ParseIV `anything'
		local anything `"`s(lhs)'"'
		local endogvars `"`s(endog)'"'
		local instvars `"`s(inst)'"'
	}
	if ("`first'`ffirst'" != "" & "`model'" != "iv") {
		di as err "options first and ffirst require instrumental variables"
		exit 198
	}

	* Split varlist into <depvar> and <indepvars> (as ms_parse_varlist)
	* (-syntax- resets `if' `in' `weight' `exp', so keep them)
	foreach m in if in weight exp {
		local keep_`m' `"``m''"'
	}
	local 0 `anything'
	syntax varlist(fv ts numeric)
	if ("`model'" == "iv") {
		local 0 `endogvars'
		syntax varlist(fv ts numeric)
		local endogvars `varlist'
		local 0 `instvars'
		syntax varlist(fv ts numeric)
		local instvars `varlist'
		local 0 `anything'
		syntax varlist(fv ts numeric)
	}
	foreach m in if in weight exp {
		local `m' `"`keep_`m''"'
	}
	gettoken depvar indepvars : varlist, bind
	if (strpos("`depvar'", ".") | strpos("`depvar'", "#") | strpos("`depvar'", "(")) {
		fvexpand `depvar'
		local depvar `r(varlist)'
		if (`: word count `depvar'' != 1) {
			di as err "more than one depvar specified: `depvar'"
			exit 198
		}
		if (strpos("`depvar'", "o.")) {
			di as err "the values of depvar are omitted: `depvar'"
			exit 198
		}
	}
	local indepvars `indepvars' // trim

// --------------------------------------------------------------------------
// Weights, vce(), absorb(), dofadjustments(), output variables
// --------------------------------------------------------------------------
	local wtype none
	local wvar
	if ("`weight'" != "") {
		unab exp : `exp', min(1) max(1) name(weight)
		confirm numeric variable `exp'
		local wvar `exp'
		local wtype = substr("`weight'", 1, 1) + "w"
	}

	if (`"`cluster'"' != "") {
		if (`"`vce'"' != "") {
			di as err "only one of cluster() and vce() can be specified"
			exit 198
		}
		local vce cluster `cluster'
	}
	if (`"`vce'`cluster'`raw_diopts'"' == "") {
		local vcetype = cond("`weight'" == "pweight", "robust", "unadjusted")
		local clustervars
		local num_clusters 0
		local stratavars
		local base_stratavars
		local bs_reps
		local bs_seed
		local bs_level
		local cmd_level
		local dkraay_bw
		local conley_lat
		local conley_lon
		local conley_cutoff
		local conley_pixel 0
		local conley_distance triangular
	}
	else {
		_rf_parse_vce, vce(`vce') weighttype(`weight') diopts(`raw_diopts')
		local vcetype `s(vcetype)'
		local clustervars `s(clustervars)'
		local num_clusters `s(num_clusters)'
		local stratavars `s(stratavars)'
		local base_stratavars `s(base_stratavars)'
		local bs_reps `s(bs_reps)'
		local bs_seed `s(bs_seed)'
		local bs_level `s(bs_level)'
		local cmd_level `s(cmd_level)'
		if ("`vcetype'" == "bootstrap" & `"`cmd_level'"' == "") local diopts `diopts' level(`bs_level')
		local dkraay_bw `s(dkraay_bw)'
		local conley_lat `s(conley_lat)'
		local conley_lon `s(conley_lon)'
		local conley_cutoff `s(cutoff)'
		local conley_pixel `s(pixel)'
		local conley_distance `s(distance)'
	}
	if ("`model'" == "iv" & inlist("`vcetype'", "hc2", "hc3")) {
		* (ivreghdfe's message; no reference defines HC2/HC3 for IV)
		di as err "vce() only supports cluster, robust, and unadjusted"
		exit 198
	}
	* ivreghdfe kernel options (bw, kernel, kiefer, dkraay, psd0/psda) and vce(dkraay)
	local userrobust = inlist("`vcetype'", "robust", "cluster") & !(`"`vce'"' == "" & "`weight'" == "pweight")
	if (`"`bw'`kernel'`kiefer'`psd0'`psda'"' == "" & `dkraay' == 0 & "`vcetype'" != "dkraay") {
		local hac 0
		local hac_kernel
		local hac_kernelkey
		local hac_bw
		local hac_kiefer 0
		local hac_psd none
		local hac_robust = inlist("`vcetype'", "robust", "cluster")
		local tvar
		local ivar
		local xtivar
		local tdelta
	}
	else {
		_rf_parse_hac, vcetype(`vcetype') clustervars(`clustervars') weighttype(`weight') userrobust(`userrobust') ///
			bw(`bw') kernel(`kernel') `kiefer' dkraay(`dkraay') `psd0' `psda'
		local hac `s(hac)'
		local hac_kernel `s(kernel)'
		local hac_kernelkey `s(kernelkey)'
		local hac_bw `s(bw)'
		local hac_kiefer `s(kiefer)'
		local hac_psd `s(psd)'
		local hac_robust `s(robust)'
		local tvar `s(tvar)'
		local ivar `s(ivar)'
		local xtivar `s(xtivar)'
		local tdelta `s(tdelta)'
	}
	local clustvar_e `clustervars'
	if (`hac') {
		local vcetype `s(vcetype)'
		local clustervars `s(clustervars)'
		local num_clusters `s(num_clusters)'
		* ivreghdfe posts e(clustvar) as given (dkraay(): the time variable)
		if (`dkraay') local clustvar_e `tvar'
	}
	local base_clustervars
	foreach dim of local clustervars {
		local parts : subinstr local dim "#" " ", all
		local base_clustervars `base_clustervars' `parts'
	}
	local base_clustervars : list uniq base_clustervars

	if (`"`wildboot'"' != "") {
		if ("`vcetype'" == "bootstrap") {
			di as err "wildboot() cannot be combined with vce(bootstrap)"
			exit 198
		}
		if ("`vcetype'" == "conley" | "`vcetype'" == "dkraay" | `hac') {
			di as err "wildboot() is not supported with dkraay, conley, or kernel/HAC variances"
			exit 198
		}
		_rf_parse_wildboot, step(pre) raw(`"`wildboot'"')
		local wb_spec `"`r(spec)'"'
		local wb_rmat "`r(rmat)'"
		local wb_rvec "`r(rvec)'"
		local wb_weights "`r(weights)'"
		local wb_boottype "`r(boottype)'"
		local wb_method "`r(method)'"
		local wb_pvaltype "`r(pvaltype)'"
		local wb_seed "`r(seed)'"
		local wb_savet "`r(savet)'"
		local wb_bc_vars "`r(bc_vars)'"
		local wb_bootcluster "`r(bootcluster)'"
		local wb_reps = r(reps)
		local wb_imposenull = r(imposenull)
		local wb_wantci = r(wantci)
		local wb_level = r(level)
		local wb_tol = r(tol)
		local wb_maxiter = r(maxiter)
	}

	capture drop __hdfe* // previously saved FEs (as reghdfe)
	local _rf_absskip 0
	if (strtrim(`"`absorb'"') == "") {
		local G 1
		local absvars "_cons"
		local extended_absvars "_cons"
		local dof_rownames "_cons"
		local fe_labels `""""'
		local all_ivars `""_cons""'
		local all_cvars `""""'
		local intercepts "1"
		local num_slopes "0"
		local all_targets `""""'
		local absfactors ""
		local slopevars ""
		local num_slots 1
		local has_intercept 1
		local save_any_fe 0
		local _rf_absskip 1
	}
	else {
		local _rf_tmp : subinstr local absorb "#" "", count(local _rf_ac1)
		local _rf_tmp : subinstr local absorb "." "", count(local _rf_ac2)
		local _rf_tmp : subinstr local absorb "(" "", count(local _rf_ac3)
		local _rf_tmp : subinstr local absorb "=" "", count(local _rf_ac4)
		local _rf_tmp : subinstr local absorb "," "", count(local _rf_ac5)
		local _rf_tmp : subinstr local absorb "-" "", count(local _rf_ac6)
		if (!`_rf_ac1' & !`_rf_ac2' & !`_rf_ac3' & !`_rf_ac4' & !`_rf_ac5' & !`_rf_ac6') {
			capture unab _rf_absexp : `absorb', name(absorb())
			if (!_rc & `"`: list dups _rf_absexp'"' == "") {
				local G : word count `_rf_absexp'
				local absvars `"`_rf_absexp'"'
				local extended_absvars `"`_rf_absexp'"'
				local absfactors `"`_rf_absexp'"'
				local slopevars ""
				local num_slots `G'
				local has_intercept 1
				local save_any_fe 0
				local dof_rownames
				local fe_labels
				local all_ivars
				local all_cvars
				local intercepts
				local num_slopes
				local all_targets
				local _rf_empty
				foreach _v of local _rf_absexp {
					local dof_rownames `dof_rownames' 1.`_v'
					local fe_labels `"`fe_labels' "[FE] 1.`_v'""'
					local all_ivars `"`all_ivars' "`_v'""'
					local all_cvars `"`all_cvars' "`_rf_empty'""'
					local intercepts `intercepts' 1
					local num_slopes `num_slopes' 0
					local all_targets `"`all_targets' "`_rf_empty'""'
				}
				local dof_rownames `dof_rownames'
				local intercepts `intercepts'
				local num_slopes `num_slopes'
				local _rf_absskip 1
			}
		}
	}
	if (!`_rf_absskip') {
		_rf_parse_absorb `absorb'
		local G `s(G)'
		local absvars `"`s(absvars)'"'
		local extended_absvars `"`s(extended_absvars)'"'
		local dof_rownames `"`s(dof_rownames)'"'
		local fe_labels `"`s(fe_labels)'"'
		local all_ivars `"`s(ivars)'"'
		local all_cvars `"`s(cvars)'"'
		local intercepts `s(intercepts)'
		local num_slopes `s(num_slopes)'
		local all_targets `"`s(targets)'"'
		local absfactors `s(factors)'
		local slopevars `s(slopevars)'
		local num_slots `s(num_slots)'
		local has_intercept `s(has_intercept)'
		local save_any_fe `s(save_any_fe)'
	}
	local is_noabsorb = (`"`absvars'"' == "_cons")

	if (`"`dofadjustments'"' == "") {
		local dofmethod pairwise clusters continuous
		local dofkey pairwise,clusters,continuous
	}
	else {
		ParseDOF, `dofadjustments'
		local dofmethod `s(dofadjustments)'
		local dofmethod : list retokenize dofmethod
		local dofkey : subinstr local dofmethod " " ",", all
		if ("`dofkey'" == "") local dofkey none
	}

	if ("`residuals'" != "" & "`residuals2'" != "") {
		di as err "only one of residuals() and residuals can be specified"
		exit 198
	}
	if ("`residuals2'" != "") {
		capture drop _reghdfe_resid // destructive, as reghdfe
		local residuals _reghdfe_resid
	}
	else if ("`residuals'" != "") {
		confirm new variable `residuals'
	}
	if ("`groupvar'" != "") confirm new variable `groupvar'

	if (`drop_singletons' == 0 & `verbose' > -1 & "`warn'" != "nowarn") {
		local url "http://scorreia.com/reghdfe/nested_within_cluster.pdf"
		di as error `"WARNING: Singleton observations not dropped; statistical significance is biased {browse "`url'":(link)}"'
	}

// --------------------------------------------------------------------------
// Sample
// --------------------------------------------------------------------------
	* touse: if + in + weight. Missing values of the plain model variables (sent to -prepare-,
	* which keeps their values for the estimation call), the absorbed factors, the slopes and the
	* cluster variables exclude an observation in the plugin, which zeroes touse for it
	* (protocol); terms with factor-variable or time-series operators are marked out here.
	* Drop the previous e(sample) before touse exists: Stata rewrites every observation when it
	* drops a variable that is not the last one. Kept when -if- may reference e().
	if ((`"`e(cmd)'"' != "" | !missing(e(N))) & !strpos(`"`if'"', "e(")) ereturn clear
	marksample touse, novarlist
	local _rf_allvars `depvar' `indepvars' `endogvars' `instvars'
	local _rf_tmp : subinstr local _rf_allvars "." "", count(local _rf_m1)
	local _rf_tmp : subinstr local _rf_allvars "#" "", count(local _rf_m2)
	if (!`_rf_m1' & !`_rf_m2') {
		local modelvars : list uniq _rf_allvars
		local rf_markvars
	}
	else {
		_rf_model split `_rf_allvars'
		local modelvars `rf_modelvars'
	}
	if ("`rf_markvars'" != "") markout `touse' `rf_markvars'
	local nmodel : word count `modelvars'

	* Factor variables sent to the plugin: absorbed factors first, then cluster/strata variables,
	* then the tsset time and panel variables of the time-series variances
	local factors `absfactors'
	foreach v in `base_clustervars' `base_stratavars' `tvar' `ivar' `wb_bc_vars' {
		if (!`: list v in factors') local factors `factors' `v'
	}
	local nfac : word count `factors'
	local nslope : word count `slopevars'

	* Resolve time-series operators (L.x) into temporary variables
	local facvars
	local factype
	foreach v of local factors {
		if (strpos("`v'", ".")) {
			tsrevar `v'
			local v `r(varlist)'
		}
		local facvars `facvars' `v'
		capture confirm string variable `v'
		local factype `factype'`=cond(_rc, "n", "s")'
	}
	local slopevars_r
	foreach v of local slopevars {
		if (strpos("`v'", ".")) {
			tsrevar `v'
			local v `r(varlist)'
		}
		local slopevars_r `slopevars_r' `v'
	}

	* absorb key: factors|intercept|slopes|save per term (1-based positions)
	local abskey none
	if (!`is_noabsorb') {
		local abskey
		forval g = 1/`G' {
			local iv : word `g' of `all_ivars'
			local cv : word `g' of `all_cvars'
			local tg : word `g' of `all_targets'
			local icpt : word `g' of `intercepts'
			local fpos
			foreach v of local iv {
				local k : list posof "`v'" in factors
				local fpos = cond("`fpos'" == "", "`k'", "`fpos'*`k'")
			}
			local spos
			foreach v of local cv {
				local k : list posof "`v'" in slopevars
				local spos = cond("`spos'" == "", "`k'", "`spos'*`k'")
			}
			if ("`spos'" == "") local spos -
			local save = ("`tg'" != "")
			local term `fpos'|`icpt'|`spos'|`save'
			local abskey = cond("`abskey'" == "", "`term'", "`abskey';`term'")
		}
	}

	* variance-estimator keys (cluster dimensions, time variables, kernel, Conley, bootstrap)
	if (inlist("`vcetype'", "unadjusted", "robust") & !`hac' & "`tvar'`ivar'" == "") {
		local rf_vceargs `""vce=`vcetype'""'
	}
	else {
		_rf_vce_args, factors(`factors') vcetype(`vcetype') clustervars(`clustervars') tvar(`tvar') ivar(`ivar') ///
			tdelta(`tdelta') dkraay_bw(`dkraay_bw') hac(`hac') kernelkey(`hac_kernelkey') bw(`hac_bw') ///
			kiefer(`hac_kiefer') psd(`hac_psd') lat(`conley_lat') lon(`conley_lon') cutoff(`conley_cutoff') ///
			pixel(`conley_pixel') distance(`conley_distance') stratavars(`stratavars') bsreps(`bs_reps') ///
			bsseed(`bs_seed') bslevel(`bs_level')
	}

	* Keys common to prepare and ols (every key=value is quoted: see protocol)
	local common `""threads=`threads'" "verbose=`plugin_verbose'""'
	if ("`serialio'" != "") local common `"`common' "serialio=1""'
	* absorber() selects the session's absorber: a prepare-only key
	local abskind
	if ("`absorber'" != "") local abskind `""absorber=`absorber'""'

// --------------------------------------------------------------------------
// Prepare: factorize, drop singletons, build the fixed-effects structure
// (or run fused single-call OLS when no FV/output/HAC/bootstrap/wildboot is needed)
// --------------------------------------------------------------------------
	_rf_load
	local args `""nfac=`nfac'" "nslope=`nslope'" "nmodel=`nmodel'" "absorb=`abskey'" "wtype=`wtype'" "singletons=`drop_singletons'""'
	local args `"`args' `rf_vceargs'"'
	if (`nfac' > 0) local args `"`args' "factype=`factype'""'
	* No if, in, weight or markout: touse is 1 everywhere and the plugin does not read it
	if (`"`if'`in'`weight'`rf_markvars'"' == "") local args `"`args' "sample=all""'

	local _rf_ols_direct = ("`model'" == "ols" & !`hac' & `"`wildboot'"' == "" ///
		& "`vcetype'" != "bootstrap" & "`residuals'`groupvar'" == "" ///
		& !`save_any_fe' & !`_rf_m1' & !`_rf_m2')
	if (`_rf_ols_direct') {
		local fullvarlist `indepvars'
		local selected `indepvars'
		local sent_full `indepvars'
		local xvars `indepvars'
		local mask
		foreach _v of local indepvars {
			local mask `mask' 1
		}
		local mask `mask'
		local nx : word count `xvars'
		local yvar `depvar'
		local report_constant = `has_intercept' & ("`constant'" != "noconstant")
		local K_all = `nx' + `report_constant'
		local collinear_tol = min(1e-6, `tolerance' / 10)
		local outvars
		local nout 0
		local pos_resid 0
		local pos_group 0
		local pos_fe 0
		local fevars
		local fevar_labels
		tempname b V doft
		local matargs `""doft=`doft'""'
		if (`K_all' > 0) {
			matrix `b' = J(1, `K_all', 0)
			matrix `V' = J(`K_all', `K_all', 0)
			local matargs `"`matargs' "b=`b'" "V=`V'""'
		}
		matrix `doft' = J(`num_slots', 5, 0)
		local tolstr = strtrim(string(`tolerance', "%21.17g"))
		local _rf_yx `yvar' `xvars'
		if (`: list _rf_yx === modelvars') {
			local rf_cached
			local _rf_sep
			local _rf_nm : word count `modelvars'
			forval _j = 1/`_rf_nm' {
				local rf_cached `rf_cached'`_rf_sep'`_j'
				local _rf_sep ,
			}
		}
		else {
			_rf_model cached `yvar' `xvars' : `modelvars'
		}
		local args `"`args' "nx=`nx'" "tol=`tolstr'" "maxiter=`iterate'" "dof=`dofkey'" "noconstant=`=("`constant'" == "noconstant")'" "cached=`rf_cached'" `matargs'"'
		local _rf_status
		_rf_load `facvars' `slopevars_r' `conley_lat' `conley_lon' `wvar' `modelvars' `touse', ols_direct `args' `common' `abskind'
		local num_singletons = scalar(__rf_num_singletons)
		if (`drop_singletons' & `num_singletons' > 0 & `verbose' > -1) {
			local ns = strtrim(string(`num_singletons', "%20.0f"))
			di as text `"(dropped `ns' {browse "http://scorreia.com/research/singletons.pdf":singleton observations})"'
		}
	}
	else {
		local args `"`args' "family=gaussian""'
		if ("`wb_bc_vars'" != "") {
			local wb_clpos
			foreach v of local wb_bc_vars {
				local k : list posof "`v'" in factors
				local wb_clpos = cond("`wb_clpos'" == "", "`k'", "`wb_clpos'*`k'")
			}
			local args `"`args' "wb_cluster=`wb_clpos'""'
		}
		local _rf_token
		_rf_load `facvars' `slopevars_r' `conley_lat' `conley_lon' `wvar' `modelvars' `touse', prepare `args' `common' `abskind'
		local token `_rf_token'
		local num_singletons = scalar(__rf_num_singletons)
		if (`drop_singletons' & `num_singletons' > 0 & `verbose' > -1) {
			local ns = strtrim(string(`num_singletons', "%20.0f"))
			di as text `"(dropped `ns' {browse "http://scorreia.com/research/singletons.pdf":singleton observations})"'
		}
		if (`hac') _rf_hac_gaps `touse' `tvar'

// --------------------------------------------------------------------------
// Regressors: expand factor variables over the final sample (as ms_expand_varlist)
// --------------------------------------------------------------------------
		local _rf_tmp : subinstr local indepvars "." "", count(local _rf_fv1)
		local _rf_tmp : subinstr local indepvars "#" "", count(local _rf_fv2)
		if (!`_rf_fv1' & !`_rf_fv2') {
			local fullvarlist `indepvars'
			local selected `indepvars'
			local sent_full `indepvars'
			local xvars `indepvars'
			local mask
			foreach _v of local indepvars {
				local mask `mask' 1
			}
			local mask `mask'
		}
		else {
			ExpandFV `indepvars', touse(`touse')
			local fullvarlist `rf_full'          // b colnames: 1b.rep78 2.rep78 ...
			local selected `rf_selected'         // sent regressors, bn form: 2bn.rep78 ...
			local sent_full `rf_sent_full'
			local mask `rf_mask'                 // 1 = sent to the plugin, 0 = base/omitted (status 1)
			local xvars
			if ("`selected'" != "") {
				if (!strpos("`selected'", ".") & !strpos("`selected'", "#")) {
					local xvars `selected'
				}
				else {
					fvrevar `selected'
					local xvars `r(varlist)'
				}
			}
		}
		if ("`model'" == "iv") {
			foreach part in endog inst {
				ExpandFV ``part'vars', touse(`touse')
				local `part'_full `rf_full'
				local `part'_selected `rf_selected'
				local `part'_sent_full `rf_sent_full'
				local `part'_mask `rf_mask'
				local `part'_revars
				if ("`rf_selected'" != "") {
					if (!strpos("`rf_selected'", ".") & !strpos("`rf_selected'", "#")) {
						local `part'_revars `rf_selected'
					}
					else {
						fvrevar `rf_selected'
						local `part'_revars `r(varlist)'
					}
				}
			}
			local nendog : word count `endog_revars'
			local ninst : word count `inst_revars'
			if (`nendog' == 0 | `ninst' == 0) {
				di as err "fixreg: endogenous regressors and excluded instruments must not be empty or omitted"
				exit 198
			}
			if (`num_clusters' > 2) {
				di as err "fixreg: IV supports at most two cluster variables"
				exit 198
			}
		}
		local nx : word count `xvars'
		if (!strpos("`depvar'", ".") & !strpos("`depvar'", "#")) {
			local yvar `depvar'
		}
		else {
			fvrevar `depvar'
			local yvar `r(varlist)'
		}

		local report_constant = `has_intercept' & ("`constant'" != "noconstant")
		local K_all = `nx' + `report_constant'
		local collinear_tol = min(1e-6, `tolerance' / 10)

// --------------------------------------------------------------------------
// Output variables (pre-created; the plugin fills kept observations)
// --------------------------------------------------------------------------
		local outvars
		local nout 0
		local pos_resid 0
		local pos_group 0
		local pos_fe
		if ("`residuals'" != "") {
			qui gen double `residuals' = .
			local outvars `outvars' `residuals'
			local pos_resid = `++nout'
		}
		if ("`groupvar'" != "") {
			qui gen long `groupvar' = .
			local outvars `outvars' `groupvar'
			local pos_group = `++nout'
		}
		local fevars
		local fevar_labels
		local slot 0
		forval g = 1/`G' {
			local tg : word `g' of `all_targets'
			local nslots_g = `: word `g' of `intercepts'' + `: word `g' of `num_slopes''
			forval h = 1/`nslots_g' {
				local ++slot
				if ("`tg'" != "") {
					local t : word `h' of `tg'
					local lab : word `slot' of `fe_labels'
					qui gen double `t' = .
					local fevars `fevars' `t'
					local fevar_labels `"`fevar_labels' "`lab'""'
					local outvars `outvars' `t'
					local ++nout
					local pos_fe = cond("`pos_fe'" == "", "`nout'", "`pos_fe',`nout'")
				}
			}
		}
		if ("`pos_fe'" == "") local pos_fe 0

// --------------------------------------------------------------------------
// IV/2SLS (ivreghdfe 1.1.4 conventions): estimate, post and display
// --------------------------------------------------------------------------
		if ("`model'" == "iv") {
		tempname b V doft S W firstm ccev cdev sy fsb fsV fss
		local nz = `ninst' + `nx'
		local K_all = `nendog' + `nx'
		matrix `b' = J(1, `K_all', 0)
		matrix `V' = J(`K_all', `K_all', 0)
		matrix `S' = J(`nz', `nz', 0)
		matrix `W' = J(`nz', `nz', 0)
		matrix `ccev' = J(1, `nendog', .)
		matrix `cdev' = J(1, `nendog', .)
		matrix `doft' = J(`num_slots', 5, 0)
		local matargs `""b=`b'" "V=`V'" "doft=`doft'" "S=`S'" "W=`W'" "ccev=`ccev'" "cdev=`cdev'""'
		if ("`vcetype'" == "bootstrap") {
			tempname bs_b bs_bias bs_se bs_z0 bs_reps_m bs_cin bs_cip bs_cib
			local bs_mats `bs_b' `bs_bias' `bs_se' `bs_z0' `bs_reps_m' `bs_cin' `bs_cip' `bs_cib'
			BootMatArgs "`bs_mats'" `K_all'
			local matargs `"`matargs' `s(args)'"'
		}
		if ("`first'`ffirst'" != "") {
			matrix `firstm' = J(21, `nendog', .)
			local matargs `"`matargs' "firstm=`firstm'""'
		}
		if ("`first'" != "") {
			* first-stage regressions land in `fsb'#, `fsV'#, `fss'# (# = endogenous position)
			forval i = 1/`nendog' {
				matrix `fsb'`i' = J(1, `nz', .)
				matrix `fsV'`i' = J(`nz', `nz', .)
				matrix `fss'`i' = J(1, 4, .)
			}
			local matargs `"`matargs' "bfirst=`fsb'" "Vfirst=`fsV'" "sfirst=`fss'""'
		}
		local tolstr = strtrim(string(`tolerance', "%21.17g"))
		local args `""token=`token'" "nx=`nx'" "nendog=`nendog'" "ninst=`ninst'" "nout=`nout'" "tol=`tolstr'" "maxiter=`iterate'" "dof=`dofkey'""'
		local args `"`args' "first=`=("`first'" != "")'" "ffirst=`=("`ffirst'" != "")'""'
		_rf_model cached `yvar' `xvars' `endog_revars' `inst_revars' : `modelvars'
		local args `"`args' "resid=`pos_resid'" "d=0" "groupvar=`pos_group'" "fe=`pos_fe'" "cached=`rf_cached'" `matargs'"'
		tempname wb_cimat
		if (`"`wildboot'"' != "") {
			_rf_parse_wildboot, step(hyp) spec(`"`wb_spec'"') rmat(`"`wb_rmat'"') rvec(`"`wb_rvec'"') ///
				fullnames(`"`endog_full' `fullvarlist'"') sentmask(`"`endog_mask' `mask'"') ///
				reps(`wb_reps') weights(`wb_weights') boottype(`wb_boottype') method(`wb_method') ///
				imposenull(`wb_imposenull') pvaltype(`wb_pvaltype') wantci(`wb_wantci') level(`wb_level') ///
				seed(`wb_seed') tol(`wb_tol') maxiter(`wb_maxiter') savet(`"`wb_savet'"') cimat(`wb_cimat')
			local args `"`args' `r(args)'"'
		}
		local _rf_status
		local _rf_wb_method
		local _rf_wb_boottype
		local _rf_wb_weights
		local _rf_wb_pvaltype
		local _rf_wb_stattype
		capture noisily _rf_load `yvar' `xvars' `endog_revars' `inst_revars' `touse' `outvars', iv `args' `common'
		if (_rc) {
			local rc = _rc
			if ("`outvars'" != "") capture drop `outvars'
			DropFirstMats `fsb' `fsV' `fss' `nendog'
			exit `rc'
		}
		local status `_rf_status'
		local nsent = `nx' + `nendog' + `ninst'
		if (`: word count `status'' != `nsent') {
			if ("`outvars'" != "") capture drop `outvars'
			DropFirstMats `fsb' `fsV' `fss' `nendog'
			di as err "fixreg: internal error: plugin returned `: word count `status'' status codes for `nsent' variables"
			exit 9999
		}
		* Stock-Yogo critical values (row 1: L1 and K1; row 2: L1 and one endogenous regressor)
		local sytables ivbias5 ivbias10 ivbias20 ivbias30 ivsize10 ivsize15 ivsize20 ivsize25
		matrix `sy' = J(2, 8, .)
		local j 0
		foreach t of local sytables {
			local ++j
			if ("`_rf_sy_`t''" != "") matrix `sy'[1, `j'] = `_rf_sy_`t''
			if ("`_rf_sy1_`t''" != "") matrix `sy'[2, `j'] = `_rf_sy1_`t''
		}
		matrix colnames `sy' = `sytables'
		matrix rownames `sy' = K1 one_endog

		* Status codes follow the plugin layout: exog, endog, inst
		local sel_all `selected' `endog_selected' `inst_selected'
		local full_all `sent_full' `endog_sent_full' `inst_sent_full'
		local exog1
		local endog1
		local inst1
		local collin
		local stat_exog
		local stat_endog
		local stat_inst
		forval j = 1/`nsent' {
			local st : word `j' of `status'
			local nm : word `j' of `full_all'
			local grp = cond(`j' <= `nx', "exog", cond(`j' <= `nx' + `nendog', "endog", "inst"))
			local stat_`grp' `stat_`grp'' `st'
			if (`st' == 0) local `grp'1 ``grp'1' `nm'
			else local collin `collin' `nm'
		}
		local k1 : word count `endog1'
		if (`verbose' > -1) {
			local ic = scalar(__rf_ic)
			di as text "(fixreg converged in `ic' iteration" cond(`ic' == 1, "", "s") ")"
			local tolfmt = string(`collinear_tol', "%3.1e")
			forval j = 1/`nsent' {
				local st : word `j' of `status'
				if (`st' == 2) di as text "note: {res}`: word `j' of `sel_all''{txt} is probably collinear with the fixed effects (all partialled-out values are close to zero; tol = `tolfmt')"
				if (`st' == 3) di as text "note: {res}`: word `j' of `full_all''{txt} omitted because of collinearity"
			}
		}

		local N = scalar(__rf_N)
		local df_r = scalar(__rf_df_r)
		* Variance descriptions as ivreghdfe; vce(dkraay [#]) means ivreghdfe's dkraay(#)
		* (Bartlett kernel, clustering on the time variable); crv3 and conley are borrowed
		local iv_hac = `hac' | ("`vcetype'" == "dkraay")
		local iv_kernel = cond("`vcetype'" == "dkraay", "Bartlett", "`hac_kernel'")
		local iv_clusters `clustervars'
		local iv_clustvar `clustvar_e'
		if ("`vcetype'" == "dkraay") {
			local iv_clusters `tvar'
			local iv_clustvar `tvar'
		}
		local iv_ncl : word count `iv_clusters'
		local iv_hacargs hac(`iv_hac') kernel(`iv_kernel') tvar(`tvar') ivar(`xtivar') robust(`hac_robust') ///
			clustvar(`iv_clustvar') clusters(`iv_clusters') kiefer(`hac_kiefer') psd(`hac_psd') bwchoice(`_rf_bwchoice')
		_rf_hac_post, `iv_hacargs' nopost
		local hacV `"`rf_hacV'"'
		local hacV2 `"`rf_hacV2'"'
		local vcestr `rf_vcestr'
		local vcetype_e `rf_vcetype'
		if ("`vcetype'" == "crv3") {
			local vcestr crv3
			local vcetype_e CRV3
		}
		if ("`vcetype'" == "conley") {
			local hacV "Statistics robust to heteroskedasticity and spatial correlation (Conley)"
			local vcestr conley
			local vcetype_e Conley
		}
		if ("`vcetype'" == "bootstrap") {
			local hacV
			local vcestr bootstrap
			local vcetype_e Bootstrap
		}

		* First-stage regressions: posted and stored as _fixreg_<endog> before the main results
		local firsteqs
		if ("`first'" != "") {
			local zfull `inst_full' `fullvarlist'
			local zmask `inst_mask' `mask'
			local i 0
			foreach en of local endog_sent_full {
				local ++i
				if (`: word `i' of `stat_endog'' != 0) continue
				tempvar fsample
				qui gen byte `fsample' = `touse'
				ExpandBV `fsb'`i' `fsV'`i' "`zmask'"
				matrix colnames `fsb'`i' = `zfull'
				matrix colnames `fsV'`i' = `zfull'
				matrix rownames `fsV'`i' = `zfull'
				_ms_findomitted `fsb'`i' `fsV'`i'
				local fdf = `fss'`i'[1, 2]
				local frmse = `fss'`i'[1, 1]
				local fdfm = `fss'`i'[1, 3]
				ereturn clear
				ereturn post `fsb'`i' `fsV'`i', esample(`fsample') depname(`en') obs(`N') dof(`fdf')
				ereturn scalar rmse = `frmse'
				ereturn scalar df_r = `fdf'
				ereturn scalar df_m = `fdfm'
				ereturn scalar k_eq = `k1'
				ereturn local cmd fixreg
				ereturn local model first
				ereturn local depvar `en'
				ereturn local title "First-stage regression: `en'"
				ereturn local hacsubtitleV "`hacV'"
				if (`"`hacV2'"' != "") ereturn local hacsubtitleV2 "`hacV2'"
				if ("`vcestr'" != "") ereturn local vce `vcestr'
				if ("`vcetype_e'" != "") ereturn local vcetype `vcetype_e'
				if (`iv_ncl' > 0) {
					ereturn local clustvar `iv_clustvar'
					PostScalar N_clust
					if (`iv_ncl' == 2) {
						ereturn local clustvar1 `: word 1 of `iv_clusters''
						ereturn local clustvar2 `: word 2 of `iv_clusters''
						PostScalar N_clust1
						PostScalar N_clust2
					}
				}
				local eqname = substr("_fixreg_" + subinstr("`en'", ".", "_", .), 1, 27)
				capture estimates store `eqname', title("First-stage regression: `en'")
				if (_rc) di as text "Unable to store first-stage regression of `en'."
				else local firsteqs `firsteqs' `eqname'
			}
		}

		* Main equation: e(b) over [endog, exog] with base/omitted levels added back
		local colnames `endog_full' `fullvarlist'
		ExpandBV `b' `V' "`endog_mask' `mask'"
		matrix colnames `b' = `colnames'
		matrix colnames `V' = `colnames'
		matrix rownames `V' = `colnames'
		_ms_findomitted `b' `V'
		* clearing first is much cheaper than letting -ereturn post- replace an existing e(sample)
		ereturn clear
		* no buildfvinfo: ivreghdfe builds it only without partialling out, and absorb always
		* partials out (ivreghdfe l.1929-1932)
		if ("`vcetype'" == "bootstrap") {
			ereturn post `b' `V', esample(`touse') depname(`depvar') obs(`N')
			local iv_scalars N df_m sdofminus dofminus center partial_ct partialcons cons nocollin ///
				inexog_ct exexog_ct endog_ct r2 r2u r2c r2_a rmse rss mss yy yyc ll chi2 p chi2df ///
				condxx condzz rankxx rankzz rankS rankV j jdf jp sargan sargandf sarganp ///
				N_clust N_clust1 N_clust2 idstat iddf idp cd cdf widstat rkf ///
				arf arfp archi2 archi2p ardf ardf_r sstat sstatp sstatdf df_a df_a_initial df_a_redundant df_a_nested
		}
		else {
			ereturn post `b' `V', esample(`touse') depname(`depvar') obs(`N') dof(`df_r')
			local iv_scalars N df_r df_m sdofminus dofminus center partial_ct partialcons cons nocollin ///
				inexog_ct exexog_ct endog_ct r2 r2u r2c r2_a rmse rss mss yy yyc ll F Fp Fdf1 Fdf2 ///
				condxx condzz rankxx rankzz rankS rankV j jdf jp sargan sargandf sarganp ///
				N_clust N_clust1 N_clust2 idstat iddf idp cd cdf widstat rkf ///
				arf arfp archi2 archi2p ardf ardf_r sstat sstatp sstatdf df_a df_a_initial df_a_redundant df_a_nested
		}
		foreach s of local iv_scalars {
			PostScalar `s'
		}
		ereturn scalar N_hdfe = `G'
		ereturn scalar N_hdfe_extended = `num_slots'
		ereturn scalar drop_singletons = `drop_singletons'
		ereturn scalar num_singletons = `num_singletons'
		ereturn scalar N_full = scalar(__rf_N_full)

		* Macros (ivreghdfe names); X = expanded list, X0 = the same with dropped variables marked
		* omitted (base levels stay), X1 = used
		local endog0
		local exog0
		local inst0
		foreach grp in exog endog inst {
			local list = cond("`grp'" == "exog", "fullvarlist", "`grp'_full")
			local mlist = cond("`grp'" == "exog", "mask", "`grp'_mask")
			local i 0
			local k 0
			foreach v of local `list' {
				local ++i
				if (`: word `i' of ``mlist''' == 1) {
					local ++k
					if (`: word `k' of `stat_`grp''' != 0) {
						_ms_put_omit `v'
						local v `s(ospec)'
					}
				}
				local `grp'0 ``grp'0' `v'
			}
		}
		ereturn local cmd fixreg
		ereturn local cmdline `"`cmdline'"'
		ereturn local model iv
		ereturn local predict fixreg_p
		ereturn local footnote _rf_footnote
		ereturn local title "IV (2SLS) estimation"
		ereturn local title2 "Absorbing `G' HDFE group`=cond(`G' == 1, "", "s")'"
		ereturn local small small
		ereturn local partialsmall small
		ereturn local ranktestcmd ranktest
		ereturn local marginsok "XB default"
		ereturn local marginsnotok "Residuals SCores"
		ereturn local hacsubtitleB "Estimates efficient for homoskedasticity only"
		ereturn local hacsubtitleV "`hacV'"
		if (`"`hacV2'"' != "") ereturn local hacsubtitleV2 "`hacV2'"
		if ("`vcestr'" != "") ereturn local vce `vcestr'
		if ("`vcetype_e'" != "") ereturn local vcetype `vcetype_e'
		if ("`vcetype'" == "bootstrap") {
			ereturn local chi2type "Wald"
			ereturn local estat_cmd fixreg_estat
		}
		if (`iv_ncl' > 0) {
			ereturn local clustvar `iv_clustvar'
			if (`iv_ncl' == 2) {
				ereturn local clustvar1 `: word 1 of `iv_clusters''
				ereturn local clustvar2 `: word 2 of `iv_clusters''
			}
		}
		_rf_hac_post, `iv_hacargs'
		if ("`vcetype'" == "dkraay") PostScalar dkraay_bw
		if ("`vcetype'" == "conley") _rf_conley_post, lat(`conley_lat') lon(`conley_lon') pixel(`conley_pixel') distance(`conley_distance')
		if ("`weight'" != "") {
			ereturn local wexp "=`wvar'"
			ereturn local wtype `weight'
		}
		foreach x in depvar depvar0 depvar1 {
			ereturn local `x' `depvar'
		}
		ereturn local instd `endog_full'
		ereturn local instd0 `endog0'
		ereturn local instd1 `endog1'
		ereturn local inexog `fullvarlist'
		ereturn local inexog0 `exog0'
		ereturn local inexog1 `exog1'
		ereturn local exexog `inst_full'
		ereturn local exexog0 `inst0'
		ereturn local exexog1 `inst1'
		ereturn local insts `inst_full' `fullvarlist'
		ereturn local insts0 `inst0' `exog0'
		ereturn local insts1 `inst1' `exog1'
		if ("`collin'" != "") ereturn local collin `collin'
		ereturn local firsteqs `firsteqs'
		ereturn local absvars `"`absvars'"'
		ereturn local extended_absvars `"`extended_absvars'"'
		ereturn local dofmethod `dofmethod'
		if ("`residuals'" != "") {
			ereturn local resid `residuals'
			label variable `residuals' "Residuals"
		}

		* Matrices over the variables actually used
		local zstat `stat_inst' `stat_exog'
		mata: _rf_k = selectindex(strtoreal(tokens(st_local("zstat"))) :== 0)
		mata: st_matrix(st_local("S"), st_matrix(st_local("S"))[_rf_k, _rf_k]); st_matrix(st_local("W"), st_matrix(st_local("W"))[_rf_k, _rf_k])
		mata: mata drop _rf_k
		foreach m in S W {
			matrix colnames ``m'' = `inst1' `exog1'
			matrix rownames ``m'' = `inst1' `exog1'
			ereturn matrix `m' = ``m''
		}
		if (`k1' > 0) {
			mata: _rf_k = selectindex(strtoreal(tokens(st_local("stat_endog"))) :== 0)
			if ("`first'`ffirst'" != "") {
				mata: st_matrix(st_local("firstm"), st_matrix(st_local("firstm"))[., _rf_k])
				matrix rownames `firstm' = rmse sheapr2 pr2 F df df_r pvalue SWF SWFdf1 SWFdf2 SWFp SWchi2 SWchi2p SWr2 ///
					APF APFdf1 APFdf2 APFp APchi2 APchi2p APr2
				matrix colnames `firstm' = `endog1'
				ereturn matrix first = `firstm'
			}
			mata: mata drop _rf_k
			if (!missing(`ccev'[1, 1])) {
				matrix `ccev' = `ccev'[1, 1..`k1']
				matrix `cdev' = `cdev'[1, 1..`k1']
				ereturn matrix ccev = `ccev'
				ereturn matrix cdev = `cdev'
			}
		}
		ereturn matrix stock_yogo = `sy'
		DropFirstMats `fsb' `fsV' `fss' `nendog'

		PostTail, doft(`doft') nslots(`num_slots') dofrows(`dof_rownames') fevars(`fevars') ///
			felabels(`fevar_labels') groupvar(`groupvar') intercepts(`intercepts') ivars(`all_ivars')
		if ("`vcetype'" == "bootstrap") {
			_rf_bs_post, b_bs(`bs_b') bias(`bs_bias') se(`bs_se') z0(`bs_z0') reps(`bs_reps_m') ///
				cin(`bs_cin') cip(`bs_cip') cib(`bs_cib') mask("`endog_mask' `mask'") ///
				kfull(`: word count `colnames'') kall(`K_all') repcons(0) strata(`stratavars') seed(`bs_seed')
		}
		if (`"`wildboot'"' != "") {
			_rf_wb_post, level(`wb_level') bootcluster(`wb_bootcluster') cimat(`wb_cimat') savet(`wb_savet') ///
				method(`_rf_wb_method') boottype(`_rf_wb_boottype') weights(`_rf_wb_weights') ///
				pvaltype(`_rf_wb_pvaltype') stattype(`_rf_wb_stattype')
		}
		Replay, `diopts' `header' `table' `footnote' `first' `ffirst'
		exit
		}

// --------------------------------------------------------------------------
// Estimate
// --------------------------------------------------------------------------
		tempname b V doft
		local matargs `""doft=`doft'""'
		if (`K_all' > 0) {
			matrix `b' = J(1, `K_all', 0)
			matrix `V' = J(`K_all', `K_all', 0)
			local matargs `"`matargs' "b=`b'" "V=`V'""'
		}
		if ("`vcetype'" == "bootstrap") {
			tempname bs_b bs_bias bs_se bs_z0 bs_reps_m bs_cin bs_cip bs_cib
			local bs_mats `bs_b' `bs_bias' `bs_se' `bs_z0' `bs_reps_m' `bs_cin' `bs_cip' `bs_cib'
			if (`K_all' > 0) {
				BootMatArgs "`bs_mats'" `K_all'
				local matargs `"`matargs' `s(args)'"'
			}
		}
		matrix `doft' = J(`num_slots', 5, 0)
		local tolstr = strtrim(string(`tolerance', "%21.17g"))
		local args `""token=`token'" "nx=`nx'" "nout=`nout'" "tol=`tolstr'" "maxiter=`iterate'" "dof=`dofkey'" "noconstant=`=("`constant'" == "noconstant")'""'
		local _rf_yx `yvar' `xvars'
		if (`: list _rf_yx === modelvars') {
			local rf_cached
			local _rf_sep
			local _rf_nm : word count `modelvars'
			forval _j = 1/`_rf_nm' {
				local rf_cached `rf_cached'`_rf_sep'`_j'
				local _rf_sep ,
			}
		}
		else {
			_rf_model cached `yvar' `xvars' : `modelvars'
		}
		local args `"`args' "resid=`pos_resid'" "d=0" "groupvar=`pos_group'" "fe=`pos_fe'" "cached=`rf_cached'" `matargs'"'
		tempname wb_cimat
		if (`"`wildboot'"' != "") {
			local wb_full `fullvarlist'
			local wb_smask `mask'
			if (`report_constant') {
				local wb_full `wb_full' _cons
				local wb_smask `wb_smask' 1
			}
			_rf_parse_wildboot, step(hyp) spec(`"`wb_spec'"') rmat(`"`wb_rmat'"') rvec(`"`wb_rvec'"') ///
				fullnames(`"`wb_full'"') sentmask(`"`wb_smask'"') ///
				reps(`wb_reps') weights(`wb_weights') boottype(`wb_boottype') method(`wb_method') ///
				imposenull(`wb_imposenull') pvaltype(`wb_pvaltype') wantci(`wb_wantci') level(`wb_level') ///
				seed(`wb_seed') tol(`wb_tol') maxiter(`wb_maxiter') savet(`"`wb_savet'"') cimat(`wb_cimat')
			local args `"`args' `r(args)'"'
		}
		local _rf_status
		local _rf_wb_method
		local _rf_wb_boottype
		local _rf_wb_weights
		local _rf_wb_pvaltype
		local _rf_wb_stattype
		capture noisily _rf_load `yvar' `xvars' `touse' `outvars', ols `args' `common'
		if (_rc) {
			local rc = _rc
			if ("`outvars'" != "") capture drop `outvars'
			exit `rc'
		}
	}
	local status `_rf_status'
	if (`: word count `status'' != `nx') {
		if ("`outvars'" != "") capture drop `outvars'
		di as err "fixreg: internal error: plugin returned `: word count `status'' status codes for `nx' regressors"
		exit 9999
	}

	* Messages that reference variable names (the plugin cannot see them)
	if (`verbose' > -1) {
		local ic = scalar(__rf_ic)
		di as text "(fixreg converged in `ic' iteration" cond(`ic' == 1, "", "s") ")"
		local tolfmt = string(`collinear_tol', "%3.1e")
		capture confirm scalar __rf_y_absorbed
		if (!_rc) {
			if (scalar(__rf_y_absorbed) == 1) {
				di as text "warning: dependent variable {res}`depvar'{txt} is likely perfectly explained by the fixed effects (tol = `tolfmt')"
			}
		}
		forval j = 1/`nx' {
			if (`: word `j' of `status'' == 2) {
				di as text "note: {res}`: word `j' of `selected''{txt} is probably collinear with the fixed effects (all partialled-out values are close to zero; tol = `tolfmt')"
			}
		}
		forval j = 1/`nx' {
			if (`: word `j' of `status'' == 3) {
				di as text "note: {res}`: word `j' of `sent_full''{txt} omitted because of collinearity"
			}
		}
	}

// --------------------------------------------------------------------------
// Post results
// --------------------------------------------------------------------------
	* Expand b and V with the base/omitted levels that were not sent; add _cons
	local colnames `fullvarlist'
	local indepvars_e `selected'
	if (`report_constant') {
		local colnames `colnames' _cons
		local indepvars_e `indepvars_e' _cons
	}
	local K_full : word count `colnames'
	if (`K_full' > `K_all') {
		tempname bf Vf
		mata: _rf_m = (strtoreal(tokens(st_local("mask"))), J(1, `report_constant', 1))
		mata: _rf_i = selectindex(_rf_m)
		mata: _rf_B = J(1, cols(_rf_m), 0); _rf_W = J(cols(_rf_m), cols(_rf_m), 0)
		if (`K_all' > 0) {
			mata: _rf_B[_rf_i] = st_matrix(st_local("b")); _rf_W[_rf_i, _rf_i] = st_matrix(st_local("V"))
		}
		mata: st_matrix(st_local("bf"), _rf_B); st_matrix(st_local("Vf"), _rf_W)
		mata: mata drop _rf_m _rf_i _rf_B _rf_W
		local b `bf'
		local V `Vf'
	}

	local N = scalar(__rf_N)
	local df_r = scalar(__rf_df_r)
	* Clustered variances (reghdfe: cluster, dkraay with the time variable as the cluster; also
	* crv3 and the kernel clusters)
	local post_clusters `clustervars'
	if ("`vcetype'" == "dkraay") local post_clusters `tvar'
	local post_ncl : word count `post_clusters'
	local _rf_need_mata = (`post_ncl' > 1 | inlist("`vcetype'", "dkraay", "conley") | `hac')
	* clearing first is much cheaper than letting -ereturn post- replace an existing e(sample)
	* (reghdfe's EreturnPost also clears first)
	if (`"`e(cmd)'"' != "" | !missing(e(N))) ereturn clear
	local _rf_noomit 0
	if (`K_full' > 0) {
		* Stata posts a V that is not positive semidefinite (as after the Cameron-Gelbach-Miller
		* fix with a constant) only when the matrix was stored by Mata, as reghdfe stores it;
		* -matrix- or a plugin give "variance matrix is nonsymmetric or highly singular".
		* Skip the Mata round-trip on guaranteed-PSD VCEs and fall back only on r(506).
		if (`_rf_need_mata') {
			mata: st_matrix(st_local("V"), st_matrix(st_local("V")))
		}
		matrix colnames `b' = `colnames'
		matrix colnames `V' = `colnames'
		matrix rownames `V' = `colnames'
		_ms_findomitted `b' `V'
		if (`K_full' == `K_all' & inlist("`: list uniq status'", "", "0")) {
			local _rf_bn : colnames `b'
			local _rf_tmp : subinstr local _rf_bn "." "", count(local _rf_nd)
			if (`_rf_nd' == 0) local _rf_noomit 1
		}
		local _rf_fvopt = cond(`_rf_m1' | `_rf_m2' | (!`_rf_noomit' & `K_full' > 0), "buildfvinfo", "")
		if (`_rf_need_mata') {
			if ("`vcetype'" == "bootstrap") ereturn post `b' `V', esample(`touse') `_rf_fvopt' depname(`depvar') obs(`N')
			else ereturn post `b' `V', esample(`touse') `_rf_fvopt' depname(`depvar') obs(`N') dof(`df_r')
		}
		else {
			tempname _rf_bsav _rf_Vsav
			matrix `_rf_bsav' = `b'
			matrix `_rf_Vsav' = `V'
			if ("`vcetype'" == "bootstrap") capture ereturn post `b' `V', esample(`touse') `_rf_fvopt' depname(`depvar') obs(`N')
			else capture ereturn post `b' `V', esample(`touse') `_rf_fvopt' depname(`depvar') obs(`N') dof(`df_r')
			if (_rc == 506) {
				mata: st_matrix(st_local("_rf_Vsav"), st_matrix(st_local("_rf_Vsav")))
				if ("`vcetype'" == "bootstrap") ereturn post `_rf_bsav' `_rf_Vsav', esample(`touse') `_rf_fvopt' depname(`depvar') obs(`N')
				else ereturn post `_rf_bsav' `_rf_Vsav', esample(`touse') `_rf_fvopt' depname(`depvar') obs(`N') dof(`df_r')
			}
			else {
				local _rf_erc = _rc
				capture matrix drop `_rf_bsav' `_rf_Vsav'
				if (`_rf_erc') exit `_rf_erc'
			}
		}
	}
	else {
		local _rf_fvopt = cond(`_rf_m1' | `_rf_m2', "buildfvinfo", "")
		if ("`vcetype'" == "bootstrap") ereturn post, esample(`touse') `_rf_fvopt' depname(`depvar') obs(`N')
		else ereturn post, esample(`touse') `_rf_fvopt' depname(`depvar') obs(`N') dof(`df_r')
	}

	* Scalars computed by the plugin (names = reghdfe e() names)
	if ("`vcetype'" == "bootstrap") {
		local ols_scalars N rank df_m tss tss_within rss mss rmse chi2 p ll ll_0 r2 r2_within r2_a r2_a_within ic converged
	}
	else {
		local ols_scalars N rank df_r df_m tss tss_within rss mss rmse F ll ll_0 r2 r2_within r2_a r2_a_within ic converged
	}
	foreach s of local ols_scalars {
		capture ereturn scalar `s' = scalar(__rf_`s')
	}
	capture confirm scalar __rf_sumweights
	if (!_rc) {
		if (!missing(scalar(__rf_sumweights))) ereturn scalar sumweights = scalar(__rf_sumweights)
	}
	ereturn scalar report_constant = `report_constant'
	if (`post_ncl' > 0) {
		capture ereturn scalar N_clust = scalar(__rf_N_clust)
		ereturn scalar N_clustervars = `post_ncl'
		forval i = 1/`post_ncl' {
			capture ereturn scalar N_clust`i' = scalar(__rf_N_clust`i')
			local cv : word `i' of `post_clusters'
			ereturn local clustvar`i' `cv'
		}
		ereturn local clustvar `post_clusters'
		if ("`vcetype'" != "bootstrap") {
			ereturn local title3 "Statistics robust to heteroskedasticity"
			if ("`vcetype'" == "dkraay") ereturn local title4 "and autocorrelation (Driscoll-Kraay)"
		}
	}
	ereturn scalar N_hdfe = `G'
	ereturn scalar N_hdfe_extended = `num_slots'
	foreach s in df_a df_a_initial df_a_redundant df_a_nested {
		capture ereturn scalar `s' = scalar(__rf_`s')
	}
	ereturn scalar drop_singletons = `drop_singletons'
	ereturn scalar num_singletons = `num_singletons'
	ereturn scalar N_full = scalar(__rf_N_full)

	* Macros
	ereturn local cmd fixreg
	ereturn local cmdline `"`cmdline'"'
	ereturn local model `model'
	ereturn local predict fixreg_p
	ereturn local estat_cmd fixreg_estat
	ereturn local footnote _rf_footnote
	ereturn local marginsnotok "Residuals SCore"
	ereturn local depvar `depvar'
	ereturn local indepvars `indepvars_e'
	ereturn local title "HDFE Linear regression"
	ereturn local title2 "Absorbing `G' HDFE group`=cond(`G' == 1, "", "s")'"
	if ("`vcetype'" == "conley") {
		ereturn local title3 "Statistics robust to heteroskedasticity"
		ereturn local title4 "and spatial correlation (Conley)"
	}
	* e(vce) and e(vcetype): reghdfe (ols, robust, cluster, dkraay), regress (hc2, hc3: Robust HC2,
	* Robust HC3), ivreghdfe's strings for the kernel options; crv3 and conley are fixreg's
	if (`hac') {
		_rf_hac_post, hac(1) kernel(`hac_kernel') tvar(`tvar') ivar(`xtivar') robust(`hac_robust') ///
			clustvar(`clustvar_e') clusters(`clustervars') kiefer(`hac_kiefer') psd(`hac_psd') bwchoice(`_rf_bwchoice')
		ereturn local vce `rf_vcestr'
		if ("`rf_vcetype'" != "") ereturn local vcetype `rf_vcetype'
		ereturn local hacsubtitleV "`rf_hacV'"
		if ("`rf_hacV2'" != "") ereturn local hacsubtitleV2 "`rf_hacV2'"
		ereturn local title3 "`rf_hacV'"
		ereturn local title4 "`rf_hacV2'"
	}
	else {
		if inlist("`vcetype'", "robust", "cluster", "dkraay") ereturn local vcetype Robust
		if inlist("`vcetype'", "hc2", "hc3") ereturn local vcetype = "Robust " + upper("`vcetype'")
		if ("`vcetype'" == "crv3") ereturn local vcetype CRV3
		if ("`vcetype'" == "conley") ereturn local vcetype Conley
		if ("`vcetype'" == "bootstrap") {
			ereturn local vcetype Bootstrap
			ereturn local chi2type "Wald"
		}
		else ereturn local vce = cond("`vcetype'" == "unadjusted", "ols", "`vcetype'")
	}
	if ("`vcetype'" == "dkraay") PostScalar dkraay_bw
	if ("`vcetype'" == "conley") _rf_conley_post, lat(`conley_lat') lon(`conley_lon') pixel(`conley_pixel') distance(`conley_distance')
	if ("`weight'" != "") {
		ereturn local wexp "= `wvar'"
		ereturn local wtype `weight'
	}
	ereturn local absvars `"`absvars'"'
	ereturn local extended_absvars `"`extended_absvars'"'
	ereturn local dofmethod `dofmethod'
	if ("`residuals'" != "") {
		ereturn local resid `residuals'
		label variable `residuals' "Residuals"
	}

	PostTail, doft(`doft') nslots(`num_slots') dofrows(`dof_rownames') fevars(`fevars') ///
		felabels(`fevar_labels') groupvar(`groupvar') intercepts(`intercepts') ivars(`all_ivars')
	if ("`vcetype'" == "bootstrap") {
		local bs_opts strata(`stratavars') seed(`bs_seed')
		if (`K_full' > 0) {
			local bs_opts b_bs(`bs_b') bias(`bs_bias') se(`bs_se') z0(`bs_z0') reps(`bs_reps_m') ///
				cin(`bs_cin') cip(`bs_cip') cib(`bs_cib') mask(`mask') ///
				kfull(`K_full') kall(`K_all') repcons(`report_constant') strata(`stratavars') seed(`bs_seed')
		}
		_rf_bs_post, `bs_opts'
	}
	if (`"`wildboot'"' != "") {
		_rf_wb_post, level(`wb_level') bootcluster(`wb_bootcluster') cimat(`wb_cimat') savet(`wb_savet') ///
			method(`_rf_wb_method') boottype(`_rf_wb_boottype') weights(`_rf_wb_weights') ///
			pvaltype(`_rf_wb_pvaltype') stattype(`_rf_wb_stattype')
	}

	Replay, `diopts' `header' `table' `footnote' `=cond(`_rf_noomit', "noomit", "")'
	c_local _rf_fast_clean `=(`_rf_ols_direct' & inlist("`vcetype'", "unadjusted", "robust", "cluster") & `post_ncl' <= 1)'
	c_local _rf_clean_cl `=(`post_ncl' == 1)'
end


program PostScalar, eclass
	args name
	capture confirm scalar __rf_`name'
	if (!_rc) ereturn scalar `name' = scalar(__rf_`name')
end


program BootMatArgs, sclass
	args mats kall
	local keys b_bs bs_bias bs_se bs_z0 bs_reps_mat ci_normal ci_percentile ci_bc
	local out
	forval i = 1/8 {
		local m : word `i' of `mats'
		local k : word `i' of `keys'
		local r = cond(`i' >= 6, 2, 1)
		local fill = cond(inlist(`i', 4, 6, 7, 8), ., 0)
		matrix `m' = J(`r', `kall', `fill')
		local out `"`out' "`k'=`m'""'
	}
	sreturn local args `"`out'"'
end


* Posts e(dof_table) and labels the saved fixed effects and the mobility-group variable (OLS and IV)
program PostTail, eclass
	syntax, doft(name) nslots(integer) [dofrows(string) fevars(string) felabels(string asis) ///
		groupvar(string) intercepts(string) ivars(string asis)]
	ereturn matrix dof_table = `doft'
	mata: st_matrixrowstripe("e(dof_table)", (J(`nslots', 1, ""), tokens(st_local("dofrows"))')); st_matrixcolstripe("e(dof_table)", (J(5, 1, ""), ("Categories" \ "Redundant" \ "Num Coefs" \ "Inexact?" \ "Nested?")))

	* Labels of saved fixed effects and of the mobility-group variable
	local i 0
	foreach t of local fevars {
		local ++i
		local lab : word `i' of `felabels'
		label variable `t' `"`lab'"'
	}
	if ("`groupvar'" != "") {
		qui count if !missing(`groupvar')
		if (r(N) == 0) {
			drop `groupvar' // no pair of intercept FEs: reghdfe does not create the variable
		}
		else {
			local pair
			local G : word count `intercepts'
			forval g = 1/`G' {
				if (`: word `g' of `intercepts'' & `: word count `pair'' < 2) {
					local iv : word `g' of `ivars'
					local iv : subinstr local iv " " "#", all
					local pair `pair' `iv'
				}
			}
			label variable `groupvar' "Mobility group between `: word 1 of `pair'' and `: word 2 of `pair''"
		}
	}
end


program ParseDOF, sclass
	syntax, [ALL NONE] [FIRSTpair PAIRwise] [CLusters] [CONTinuous]

	* Select all methods by default
	if ("`none'`firstpair'`pairwise'`clusters'`continuous'" == "") local all "all"

	opts_exclusive "`all' `none' `firstpair' `pairwise'" dofadjustments
	opts_exclusive "`all' `none' `clusters'" dofadjustments
	opts_exclusive "`all' `none' `continuous'" dofadjustments

	local opts `pairwise' `firstpair' `clusters' `continuous'
	if ("`all'" != "") local opts pairwise clusters continuous
	sreturn local dofadjustments "`opts'"
end


* 2.rep78 -> 2bn.rep78 ; 2.rep78#1b.foreign -> 2bn.rep78#1bn.foreign (as ms_expand_varlist)
program AddBN
	local part `0'
	local re "^([0-9]+)b?([.LFSD])"
	if (regexm("`part'", `"`re'"')) {
		local part = regexr("`part'", "`re'", regexs(1) + "bn" + regexs(2))
	}
	local re "#([0-9]+)b?([.LFSD])"
	local loop = strpos("`part'", "#")
	local old `part'
	while (`loop') {
		if (regexm("`part'", `"`re'"')) {
			local part = regexr("`part'", "`re'", "#" + regexs(1) + "bn" + regexs(2))
		}
		local loop = "`old'" != "`part'"
		local old `part'
	}
	c_local part `part'
end


* ParseIV <depvar [exog] (endog = inst) [exog]> : s(lhs) depvar and exogenous, s(endog), s(inst)
program ParseIV, sclass
	local s `"`0'"'
	local p1 = strpos(`"`s'"', "(")
	local p2 = strpos(`"`s'"', ")")
	if (`p1' == 0 | `p2' < `p1') {
		di as err "fixreg: instrumental-variable syntax is depvar [exogvars] (endogvars = instruments)"
		exit 198
	}
	local before = substr(`"`s'"', 1, `p1' - 1)
	local inside = substr(`"`s'"', `p1' + 1, `p2' - `p1' - 1)
	local after = substr(`"`s'"', `p2' + 1, .)
	if (strpos(`"`after'"', "(") | strpos(`"`after'"', ")") | strpos(`"`before'"', "=")) {
		di as err "fixreg: only one (endogvars = instruments) group is allowed"
		exit 198
	}
	local eq = strpos(`"`inside'"', "=")
	if (`eq' == 0 | strpos(substr(`"`inside'"', `eq' + 1, .), "=")) {
		di as err "fixreg: instrumental-variable syntax is depvar [exogvars] (endogvars = instruments)"
		exit 198
	}
	local endog = strtrim(substr(`"`inside'"', 1, `eq' - 1))
	local inst = strtrim(substr(`"`inside'"', `eq' + 1, .))
	if (`"`endog'"' == "" | `"`inst'"' == "") {
		di as err "fixreg: both endogenous variables and excluded instruments are required"
		exit 198
	}
	sreturn local lhs `before' `after'
	sreturn local endog `endog'
	sreturn local inst `inst'
end


* ExpandFV varlist, touse() : fvexpand over the sample (as ms_expand_varlist); c_locals
*   rf_full (all levels, e(b) names), rf_selected (sent, bn form), rf_sent_full, rf_mask (1 = sent)
* (fvrevar must run in the caller: its temporary variables belong to the calling program)
program ExpandFV
	syntax [anything], touse(name)
	local full
	local selected
	local sent_full
	local mask
	if (`"`anything'"' != "") {
		fvexpand `anything' if `touse'
		local full `r(varlist)'
		foreach part of local full {
			_ms_parse_parts `part'
			if (r(omit) == 0) {
				local sent_full `sent_full' `part'
				AddBN `part'
				local selected `selected' `part'
				local mask `mask' 1
			}
			else {
				local mask `mask' 0
			}
		}
	}
	c_local rf_full `full'
	c_local rf_selected `selected'
	c_local rf_sent_full `sent_full'
	c_local rf_mask `mask'
end


* ExpandBV b V "mask" : expands b (1xk) and V (k x k) in place to the length of mask (1 = present)
program ExpandBV
	args b V mask
	mata: _rf_m = strtoreal(tokens(st_local("mask"))); _rf_i = selectindex(_rf_m)
	mata: _rf_B = J(1, cols(_rf_m), 0); _rf_W = J(cols(_rf_m), cols(_rf_m), 0)
	mata: _rf_B[_rf_i] = st_matrix(st_local("b")); _rf_W[_rf_i, _rf_i] = st_matrix(st_local("V"))
	mata: st_matrix(st_local("b"), _rf_B); st_matrix(st_local("V"), _rf_W)
	mata: mata drop _rf_m _rf_i _rf_B _rf_W
end


program DropFirstMats
	args b V s n
	forval i = 1/`n' {
		capture matrix drop `b'`i' `V'`i' `s'`i'
	}
end


* ---------------------------------------------------------------------------------------------
* IV display (ivreg2/ivreghdfe 1.1.4 layout: DispMain, DispFirst, DispFFirst, DispSFirst)
* ---------------------------------------------------------------------------------------------
program ReplayIV, rclass
	syntax [, noHEader noTABle noFOOTnote FIRST FFIRST *]
	if ("`first'" != "") DispFirstIV
	if ("`first'`ffirst'" != "") DispFFirstIV
	if ("`header'" == "") DispHeaderIV
	if ("`table'" == "") NoClustNote _coef_table, `options'
	return add
	if ("`footnote'" == "") {
		DispFooterIV
		_rf_footnote
	}
	if ("`table'" == "" & `"`e(wb_method)'"' != "") _rf_wb_table
end


program ReplayFirst, rclass
	syntax [, *]
	di
	di as text "First-stage regression of `e(depvar)':"
	if ("`e(hacsubtitleV)'" != "") di as text _n "`e(hacsubtitleV)'"
	di as text "Number of obs = " _col(31) as res %8.0f e(N)
	if ("`e(clustvar)'" != "") {
		if ("`e(clustvar2)'" == "") di as text "Number of clusters (`e(clustvar)') = " _col(33) as res %6.0f e(N_clust)
		else {
			di as text "Number of clusters (`e(clustvar1)') = " _col(33) as res %6.0f e(N_clust1)
			di as text "Number of clusters (`e(clustvar2)') = " _col(33) as res %6.0f e(N_clust2)
		}
	}
	* e(k_eq) = K1 as ivreghdfe posts it; one equation is shown (as ivreghdfe's DispSFirst)
	NoClustNote ereturn display, neq(1) `options'
	return add
end


* NoClustNote <display command> : runs it with e(clustvar) cleared, as ivreg2 does to suppress
* the "Std. err. adjusted for # clusters" line (the header already reports the clusters)
program NoClustNote, eclass
	local cluster `e(clustvar)'
	ereturn local clustvar
	capture noisily `0'
	local rc = _rc
	ereturn local clustvar `cluster'
	exit `rc'
end


* DispList varlist, col(#) : variable list wrapped at 80 columns (ivreg2 Disp)
program DispList
	syntax [anything] [, col(integer 15)]
	local maxlen = 80 - `col'
	local len 0
	local first 1
	foreach vn in `anything' {
		_ms_parse_parts `vn'
		if (!r(omit)) {
			local vnlen : length local vn
			if (`len' + `vnlen' > `maxlen') {
				di
				local first 1
				local len = `vnlen'
			}
			else local len = `len' + `vnlen' + 1
			if (`first') {
				local first 0
				di as text _col(`col') "`vn'" _c
			}
			else di as text " `vn'" _c
		}
	}
	di
end


* DispSY, row(#) col1(#) col2(#) : Stock-Yogo critical values of e(stock_yogo); r(cdmissing)
program DispSY, rclass
	syntax, row(integer) col1(integer) col2(integer)
	local labels `"" 5% maximal IV relative bias" "10% maximal IV relative bias" "20% maximal IV relative bias" "30% maximal IV relative bias" "10% maximal IV size" "15% maximal IV size" "20% maximal IV size" "25% maximal IV size""'
	local missing 1
	tempname sy
	capture matrix `sy' = e(stock_yogo)
	if (!_rc) {
		forval j = 1/8 {
			if (!missing(`sy'[`row', `j'])) {
				local lab : word `j' of `labels'
				di as text _col(`col1') "`lab'" as res _col(`col2') %6.2f `sy'[`row', `j']
				local missing 0
			}
		}
	}
	return scalar cdmissing = `missing'
end


program DispHeaderIV
	di as text _n "`e(title)'"
	di as text "{hline `=length("`e(title)'")'}"
	if ("`e(hacsubtitleB)'" != "") di as text _n "`e(hacsubtitleB)'" _c
	if ("`e(hacsubtitleV)'" != "") di as text _n "`e(hacsubtitleV)'"
	if ("`e(hacsubtitleV2)'" != "") di as text "`e(hacsubtitleV2)'"
	if ("`e(kernel)'" != "") {
		di as text "  kernel=`e(kernel)'; bandwidth=" `e(bw)'
		if ("`e(bwchoice)'" != "") di as text "  `e(bwchoice)'"
		di as text "  time variable (t):  " as res e(tvar)
		if ("`e(ivar)'" != "") di as text "  group variable (i): " as res e(ivar)
	}
	di
	if ("`e(clustvar)'" != "") {
		if ("`e(clustvar2)'" == "") {
			local N_clust = e(N_clust)
			local clustvar `e(clustvar)'
		}
		else {
			local N_clust = e(N_clust1)
			local clustvar `e(clustvar1)'
		}
		di as text "Number of clusters (`clustvar') = " _col(33) as res %6.0f `N_clust' _c
	}
	di as text _col(55) "Number of obs = " as res %8.0f e(N)
	if ("`e(vce)'" == "bootstrap") {
		if (!missing(e(N_strata))) {
			di as text "Number of strata (`e(strata)') = " _col(33) as res %6.0f e(N_strata) _c
		}
		di as text _col(55) "Replications  = " as res %8.0f e(N_reps)
		local chi2df = cond(!missing(e(chi2df)), e(chi2df), e(df_m))
		di as text _c _col(55) "Wald chi2(" as res %2.0f `chi2df' as text ") = "
		if (e(chi2) < 99999) di as res %8.2f e(chi2)
		else di as res %8.2e e(chi2)
		di as text _col(55) "Prob > chi2   = " as res %8.4f e(p)
	}
	else {
		if ("`e(clustvar2)'" != "") di as text "Number of clusters (`e(clustvar2)') = " _col(33) as res %6.0f e(N_clust2) _c
		di as text _c _col(55) "F(" %3.0f e(Fdf1) "," %6.0f e(Fdf2) ") = "
		if (e(F) < 99999) di as res %8.2f e(F)
		else di as res %8.2e e(F)
		di as text _col(55) "Prob > F      = " as res %8.4f e(Fp)
	}
	di as text "Total (centered) SS     = " as res %12.0g e(yyc) _c
	di as text _col(55) "Centered R2   = " as res %8.4f e(r2c)
	di as text "Total (uncentered) SS   = " as res %12.0g e(yy) _c
	di as text _col(55) "Uncentered R2 = " as res %8.4f e(r2u)
	di as text "Residual SS             = " as res %12.0g e(rss) _c
	di as text _col(55) "Root MSE      = " as res %8.4g e(rmse)
	di
end


program DispFooterIV
	* Identification statistics are robust with any non-iid variance (vcetype or kernel); the
	* Hansen/Sargan label follows e(vcetype) alone (ivreghdfe)
	local robust = ("`e(vcetype)'`e(kernel)'" != "")
	local jrobust = ("`e(vcetype)'" != "")
	if ("`e(instd1)'" != "" & !missing(e(idstat))) {
		di as text _c "Underidentification test"
		if (!`robust') di as text _c " (Anderson canon. corr. LM statistic):"
		else di as text _c " (Kleibergen-Paap rk LM statistic):"
		di as res _col(71) %8.3f e(idstat)
		di as text _col(52) "Chi-sq(" as res e(iddf) as text ") P-val =  " as res _col(73) %6.4f e(idp)
		di as text "{hline 78}"
		di as text "Weak identification test (Cragg-Donald Wald F statistic):" as res _col(71) %8.3f e(cdf)
		if (`robust') di as text "                         (Kleibergen-Paap rk Wald F statistic):" as res _col(71) %8.3f e(widstat)
		di as text _c "Stock-Yogo weak ID test critical values:"
		DispSY, row(1) col1(42) col2(73)
		if (r(cdmissing)) di as text _col(64) "<not available>"
		else {
			di as text "Source: Stock-Yogo (2005).  Reproduced by permission."
			if (`robust') di as text "NB: Critical values are for Cragg-Donald F statistic and i.i.d. errors."
		}
		di as text "{hline 78}"
	}
	if (!missing(e(j))) {
		if (`jrobust') di as text _c "Hansen J statistic (overidentification test of all instruments):"
		else di as text _c "Sargan statistic (overidentification test of all instruments):"
		di as res _col(71) %8.3f e(j)
		if (e(jdf)) di as text _col(52) "Chi-sq(" as res e(jdf) as text ") P-val =  " as res _col(73) %6.4f e(jp)
		else di as text _col(50) "(equation exactly identified)"
	}
	else {
		di as err "Warning: estimated covariance matrix of moment conditions not of full rank."
		di as err "         overidentification statistic not reported, and standard errors and"
		di as err "         model tests should be interpreted with caution."
		di as err "Possible causes:"
		if ("`e(N_clust)'" != "") di as err "         number of clusters insufficient to calculate robust covariance matrix"
		if ("`e(kernel)'" != "") {
			di as err "         covariance matrix of moment conditions not positive definite"
			di as err "         covariance matrix uses too many lags"
		}
		di as err "         singleton dummy variable (dummy with one 1 and N-1 0s or vice versa)"
	}
	di as text "{hline 78}"
	if (e(endog_ct)) {
		di as text "Instrumented:" _c
		DispList `e(instd1)', col(23)
	}
	if (e(inexog_ct)) {
		di as text "Included instruments:" _c
		DispList `e(inexog1)', col(23)
	}
	if (e(exexog_ct)) {
		di as text "Excluded instruments:" _c
		DispList `e(exexog1)', col(23)
	}
	di as text "Partialled-out:" _c
	DispList _cons, col(23)
	di as text _col(23) "nb: total SS, model F and R2s are after partialling-out;"
	di as text _col(23) "    any small-sample adjustments include partialled-out"
	di as text _col(23) "    variables in regressor count K"
	if ("`e(collin)'" != "") {
		di as text "Dropped collinear:" _c
		DispList `e(collin)', col(23)
	}
	di as text "{hline 78}"
end


program DispFirstIV
	tempname fm ivest
	capture matrix `fm' = e(first)
	if (_rc) {
		di _n as text "Unable to display first-stage estimates; e(first) is missing"
		exit
	}
	di as text _n "First-stage regressions"
	di as text "{hline 23}"
	di
	local i 0
	foreach eqname in `e(firsteqs)' {
		local ++i
		_estimates hold `ivest', copy
		capture estimates restore `eqname'
		if (_rc) {
			di _n as text "Unable to list stored estimation `eqname'."
		}
		else {
			estimates replay `eqname', noheader
			di as text "F test of excluded instruments:"
			di as text "  F(" %3.0f `fm'[5, `i'] "," %6.0f `fm'[6, `i'] ") = " as res %8.2f `fm'[4, `i']
			di as text "  Prob > F      = " as res %8.4f `fm'[7, `i']
			di as text "Sanderson-Windmeijer multivariate F test of excluded instruments:"
			di as text "  F(" %3.0f `fm'[9, `i'] "," %6.0f `fm'[10, `i'] ") = " as res %8.2f `fm'[8, `i']
			di as text "  Prob > F      = " as res %8.4f `fm'[11, `i']
			di
		}
		_estimates unhold `ivest'
	}
end


program DispFFirstIV
	tempname fm
	capture matrix `fm' = e(first)
	if (_rc) {
		di _n as text "Unable to display summary of first-stage estimates; e(first) is missing"
		exit
	}
	local endo : colnames `fm'
	* robust: any non-iid variance (ivreghdfe tests "`e(vcetype)'`e(kernel)'")
	local robust "`e(vcetype)'`e(kernel)'"
	local cluster "`e(clustvar)'"
	local kernel "`e(kernel)'"
	di
	di as text _n "Summary results for first-stage regressions"
	di as text "{hline 43}"
	di
	di _c as text _col(44) "(Underid)"
	di as text _col(65) "(Weak id)"
	di _c as text "Variable     |"
	di _c as text _col(16) "F("
	di _c as res _col(17) %3.0f `fm'[5, 1] as text "," as res %6.0f `fm'[6, 1] as text ")  P-val"
	di _c as text _col(37) "|"
	di _c as text _col(39) "SW Chi-sq("
	di _c as res %3.0f `fm'[9, 1] as text ") P-val"
	di _c as text _col(60) "|"
	di _c as text _col(62) "SW F("
	di as res _col(67) %3.0f `fm'[9, 1] as text "," as res %6.0f `fm'[10, 1] as text ")"
	local i 0
	foreach vn of local endo {
		local ++i
		if (length("`vn'") > 12) local vn = substr("`vn'", 1, 12)
		di _c as res %-12s "`vn'" _col(14) as text "|" _col(18) as res %8.2f `fm'[4, `i']
		di _c _col(28) as res %8.4f `fm'[7, `i']
		di _c _col(37) as text "|" _col(42) as res %8.2f `fm'[12, `i'] _col(51) as res %8.4f `fm'[13, `i']
		di _col(60) as text "|" _col(65) as res %8.2f `fm'[8, `i']
	}
	di
	local rtype
	if ("`e(vcetype)'`cluster'" != "") {
		if ("`cluster'" != "") local rtype "cluster-robust"
		else if ("`kernel'" != "") local rtype "heteroskedasticity and autocorrelation-robust"
		else local rtype "heteroskedasticity-robust"
	}
	else if ("`kernel'" != "") local rtype "autocorrelation-robust"
	if ("`rtype'" != "") {
		di as text "NB: first-stage test statistics `rtype'"
		di
	}
	di as text "Stock-Yogo weak ID F test critical values for single endogenous regressor:"
	DispSY, row(2) col1(36) col2(67)
	if (r(cdmissing)) di as text _col(64) "<not available>"
	else {
		di as text "Source: Stock-Yogo (2005).  Reproduced by permission."
		if ("`robust'" == "") di as text "NB: Critical values are for Sanderson-Windmeijer F statistic."
		else di as text "NB: Critical values are for i.i.d. errors only."
		di
	}
	if (e(iddf) != `fm'[9, 1]) {
		di as err "Warning: Error in calculating first-stage id statistics above;"
		di as err "         dof of SW statistics is " `fm'[9, 1] ", should be L-(K-1)=`e(iddf)'."
	}
	di as text "Underidentification test"
	di as text "Ho: matrix of reduced form coefficients has rank=K1-1 (underidentified)"
	di as text "Ha: matrix has rank=K1 (identified)"
	if ("`robust'" == "") di as res "Anderson canon. corr. LM statistic" _c
	else di as res "Kleibergen-Paap rk LM statistic" _c
	di as text _col(42) "Chi-sq(" as res e(iddf) as text ")=" %-7.2f as res e(idstat) _col(61) as text "P-val=" %6.4f as res e(idp)
	di
	di as text "Weak identification test"
	di as text "Ho: equation is weakly identified"
	di as res "Cragg-Donald Wald F statistic" _col(65) %8.2f e(cdf)
	if ("`robust'" != "") di as res "Kleibergen-Paap Wald rk F statistic" _col(65) %8.2f e(rkf)
	di
	di as text "Stock-Yogo weak ID test critical values for K1=`e(endog_ct)' and L1=`e(exexog_ct)':"
	DispSY, row(1) col1(36) col2(67)
	if (r(cdmissing)) di as text _col(64) "<not available>"
	else {
		di as text "Source: Stock-Yogo (2005).  Reproduced by permission."
		if ("`robust'" != "") di as text "NB: Critical values are for Cragg-Donald F statistic and i.i.d. errors."
	}
	di
	di as text "Weak-instrument-robust inference"
	di as text "Tests of joint significance of endogenous regressors B1 in main equation"
	di as text "Ho: B1=0 and orthogonality conditions are valid"
	di as res _c "Anderson-Rubin Wald test"
	di as text _col(36) "F(" as res e(ardf) as text "," as res e(ardf_r) as text ")=" _col(49) as res %7.2f e(arf) _col(61) as text "P-val=" as res %6.4f e(arfp)
	di as res _c "Anderson-Rubin Wald test"
	di as text _col(36) "Chi-sq(" as res e(ardf) as text ")=" _col(49) as res %7.2f e(archi2) _col(61) as text "P-val=" as res %6.4f e(archi2p)
	di as res _c "Stock-Wright LM S statistic"
	di as text _col(36) "Chi-sq(" as res e(sstatdf) as text ")=" _col(49) as res %7.2f e(sstat) _col(61) as text "P-val=" as res %6.4f e(sstatp)
	di
	if ("`rtype'" != "") {
		di as text "NB: Underidentification, weak identification and weak-identification-robust"
		di as text "    test statistics `rtype'"
		di
	}
	if ("`cluster'" != "" & "`e(clustvar2)'" == "") di as text "Number of clusters             N_clust  = " as res %10.0f e(N_clust)
	else if ("`e(clustvar2)'" != "") {
		di as text "Number of clusters (1)         N_clust1 = " as res %10.0f e(N_clust1)
		di as text "Number of clusters (2)         N_clust2 = " as res %10.0f e(N_clust2)
	}
	di as text "Number of observations               N  = " as res %10.0f e(N)
	di as text "Number of regressors                 K  = " as res %10.0f e(rankxx)
	di as text "Number of endogenous regressors      K1 = " as res %10.0f e(endog_ct)
	di as text "Number of instruments                L  = " as res %10.0f e(rankzz)
	di as text "Number of excluded instruments       L1 = " as res %10.0f e(ardf)
end


version 16
mata:
// r(table) as _coef_table builds it: rows b se t pvalue ll ul df crit eform; omitted and base
// coefficients (r(omit) from _ms_omit_info) get missing se, t, pvalue, ll and ul. Also posts the
// statistic labels e(_r_z__CL) and e(_r_z_abs__CL) that _coef_table leaves in e().
void _rf_rtable(string scalar name, real scalar level, | real scalar noomit)
{
	real rowvector b, se, t, p, omit
	real scalar k, df, crit
	b = st_matrix("e(b)")
	k = cols(b)
	se = sqrt(diagonal(st_matrix("e(V)")))'
	if (args() < 3 | noomit == 0) {
		omit = st_matrix("r(omit)")
		se = se :/ (omit :== 0)
	}
	df = st_numscalar("e(df_r)")
	if (missing(df)) {
		crit = invnormal(1 - (100 - level) / 200)
		t = b :/ se
		p = 2 :* normal(-abs(t))
	}
	else {
		crit = invttail(df, (100 - level) / 200)
		t = b :/ se
		p = 2 :* ttail(df, abs(t))
	}
	st_matrix(name, (b \ se \ t \ p \ b - crit :* se \ b + crit :* se \ J(1, k, df) \ J(1, k, crit) \ J(1, k, 0)))
	st_matrixrowstripe(name, (J(9, 1, ""), ("b" \ "se" \ (missing(df) ? "z" : "t") \ "pvalue" \ "ll" \ "ul" \ "df" \ "crit" \ "eform")))
	st_global("e(_r_z__CL)", missing(df) ? "z" : "t")
	st_global("e(_r_z_abs__CL)", missing(df) ? "|z|" : "|t|")
	st_matrixcolstripe(name, st_matrixcolstripe("e(b)"))
}
end
