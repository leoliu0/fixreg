*! version 0.6.1  fixreg: estimation engine shared by fixppml (Poisson) and fixlogit (logit)
*! Syntax, messages and e() of fixppml mirror ppmlhdfe 2.3.3 (Correia, Guimaraes, Zylkin).
*
* Usage (from fixppml.ado / fixlogit.ado):  _rf_glm poisson|logit <command arguments>
program _rf_glm, eclass
	version 16
	gettoken family 0 : 0
	local cmd = cond("`family'" == "poisson", "fixppml", "fixlogit")
	local cmdline `"`cmd' `0'"'
	if (`"`e(cmd)'"' != "") ereturn clear

// --------------------------------------------------------------------------
// Syntax
// --------------------------------------------------------------------------
	#delimit ;
	syntax varlist(fv ts numeric) [if] [in] [pw fw/] [,
		Absorb(string) NOAbsorb
		VCE(string) CLuster(string)
		BW(string) kernel(string) kiefer dkraay(integer 0) psd0 psda
		EXPosure(varname numeric) OFFset(varname numeric)
		EForm IRr OR
		GUESS(string) TOLerance(real 1e-8) MAXITerations(integer 10000)
		SEParation(string)
		D(name) D2
		ITOLerance(real -1)
		KEEPSINgletons
		THReads(integer 0) Verbose(integer 0) noLog SERIALio
		noHEader noTABle noFOOTnote
		TEChnique(string) TRAnsform(string) ACCELeration(string) POOLsize(string)
		ABSORBER(string)
		TAGSEP(name) ZVARname(name)
		ANalytical JACKknife APE SS1 SS2 JS SJ JJ DOUBLE MULtiple(integer 0) Individuals Time
		LAGS(integer 0) IBIAS(string) TBIAS(string) POPulation(string) NETwork
		WILDboot(string asis)
		* ] ;
	#delimit cr
	* absorber(fast|dense) is an undocumented debugging option (dense = explicit-dummy reference)

// --------------------------------------------------------------------------
// Validate options
// --------------------------------------------------------------------------
	foreach opt in technique transform acceleration poolsize {
		if (`"``opt''"' != "") di as text "(`cmd': option `opt'() ignored)"
	}
	local raw_diopts `"`options'"'
	if (`"`options'"' != "") {
		_get_diopts diopts options, `options'
		if (`"`options'"' != "") {
			di as err `"option `options' not allowed"'
			exit 198
		}
	}
	else {
		local diopts
	}
	* tagsep()/zvarname(): ppmlhdfe's options to identify the separated observations (no estimation)
	local is_tagsep = ("`tagsep'" != "")
	if ("`family'" == "logit" & "`tagsep'`zvarname'" != "") {
		di as err "options tagsep() and zvarname() not allowed with fixlogit"
		exit 198
	}
	if ("`zvarname'" != "" & !`is_tagsep') {
		di as err "option zvarname() requires tagsep()"
		exit 198
	}
	if (`is_tagsep' & "`tagsep'" == "`zvarname'") {
		di as err "tagsep() and zvarname() must name different variables"
		exit 198
	}
	if ("`noabsorb'" != "" & `"`absorb'"' != "") {
		di as err "options absorb() and noabsorb are mutually exclusive"
		exit 198
	}
	if ("`exposure'" != "" & "`offset'" != "") {
		di as err "only one of offset() or exposure() can be specified"
		exit 198
	}
	if ("`family'" == "logit") {
		foreach opt in exposure eform irr guess {
			if (`"``opt''"' != "") {
				di as err "option `opt'() not allowed with fixlogit"
				exit 198
			}
		}
	}
	else if ("`or'" != "") {
		di as err "option or not allowed with fixppml (use eform or irr)"
		exit 198
	}
	if !(`tolerance' > 0 & `tolerance' <= 1) {
		di as err "tolerance must be a real between 0 and 1"
		exit 198
	}
	if (`maxiterations' < 1) {
		di as err "maxiterations() must be a positive integer"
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
	local eform `eform'`irr'
	if ("`eform'" != "") local eform eform

	* guess() (ppmlhdfe): simple (default) or ols
	if (inlist("`guess'", "", "default")) local guess simple
	if (!inlist("`guess'", "simple", "ols")) {
		di as err `"guess() invalid; valid initial value options are "simple" and "ols""'
		exit 198
	}

	* separation(): ppmlhdfe tokens; simplex is an alias of relu
	if ("`family'" == "poisson") {
		local all_techniques "fe relu simplex mu"
		local separation = subinstr(`"`separation'"', "ir", "relu", 1)
		if inlist("`separation'", "", "def", "default", "standard", "auto", "on") local separation "fe simplex relu"
		if inlist("`separation'", "all", "full") local separation "`all_techniques'"
		if inlist("`separation'", "no", "off", "none") local separation
	}
	else {
		local all_techniques "fe mu"
		if inlist("`separation'", "", "def", "default", "standard", "auto", "on") local separation "fe"
		if inlist("`separation'", "all", "full") local separation "`all_techniques'"
		if inlist("`separation'", "no", "off", "none") local separation
	}
	local separation : list retokenize separation
	if ("`: list separation - all_techniques'" != "") {
		di as err `"separation(`separation') not allowed"'
		exit 198
	}
	* ppmlhdfe applies the fe rule only while dropping singletons
	local sep_fe = `: list posof "fe" in separation' > 0
	if ("`family'" == "poisson") local sep_fe = `sep_fe' & `drop_singletons'
	local glmsep
	if (`: list posof "relu" in separation' | `: list posof "simplex" in separation') local glmsep relu
	if (`: list posof "mu" in separation') local glmsep = cond("`glmsep'" == "", "mu", "`glmsep',mu")
	if ("`glmsep'" == "") local glmsep none
	* tagsep(): as ppmlhdfe, separation() is overridden by relu and nothing is estimated. Prepare
	* drops singletons only (sep_fe 0); the core's separation rounds apply the fe rule themselves.
	if (`is_tagsep') {
		di as text "{bf: (identifying separated observations instead of running regressions)}"
		local separation relu
		local sep_fe 0
		local glmsep relu
	}

	* d(): sum of the fixed effects
	if ("`d2'" != "") {
		if ("`d'" != "") {
			di as err "d() syntax error"
			exit 198
		}
		local d = cond("`family'" == "poisson", "_ppmlhdfe_d", "_fixlogit_d")
		capture drop `d' // destructive, as ppmlhdfe
	}
	else if ("`d'" != "") {
		confirm new variable `d'
	}

// --------------------------------------------------------------------------
// Variables, weights, vce(), absorb()
// --------------------------------------------------------------------------
	gettoken depvar indepvars : varlist, bind
	if (strpos("`depvar'", ".") | strpos("`depvar'", "#") | strpos("`depvar'", "(")) {
		fvexpand `depvar'
		local depvar `r(varlist)'
	}
	if (`: word count `depvar'' != 1) {
		di as err "more than one depvar specified: `depvar'"
		exit 198
	}
	if (strpos("`depvar'", "o.")) {
		di as err "the values of depvar are omitted: `depvar'"
		exit 198
	}
	local indepvars `indepvars'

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
	if ("`family'" == "logit" & inlist(`"`vce'"', "oim", "ols")) local vce
	if (`"`vce'`cluster'`raw_diopts'"' == "") {
		local vcetype = cond("`family'" == "poisson" | "`weight'" == "pweight", "robust", "unadjusted")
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
		* PPML uses robust standard errors
		if ("`family'" == "poisson" & "`vcetype'" == "unadjusted") local vcetype robust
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
	* ivreghdfe kernel options (borrowed) and vce(dkraay); Poisson is always robust (ppmlhdfe)
	local userrobust = inlist("`vcetype'", "robust", "cluster") & ("`family'" == "poisson" | !(`"`vce'"' == "" & "`weight'" == "pweight"))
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
		if (`dkraay') local clustvar_e `tvar'
	}
	local base_clustervars
	foreach dim of local clustervars {
		local parts : subinstr local dim "#" " ", all
		local base_clustervars `base_clustervars' `parts'
	}
	local base_clustervars : list uniq base_clustervars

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
		local save_any_fe `s(save_any_fe)'
	}
	local is_noabsorb = (`"`absvars'"' == "_cons")

	if ("`vcetype'" == "bootstrap" & ("`analytical'`jackknife'`ape'" != "" | `is_tagsep')) {
		di as err "vce(bootstrap) cannot be combined with bias correction, ape, or tagsep()"
		exit 198
	}
	if ("`vcetype'" == "bootstrap" & `"`wildboot'"' != "") {
		di as err "wildboot() cannot be combined with vce(bootstrap)"
		exit 198
	}

	* Bias correction and average partial effects (fixlogit; logitfe's options): _rf_parse_bc
	if (`"`analytical'`jackknife'`ape'`ss1'`ss2'`js'`sj'`jj'`double'`individuals'`time'`ibias'`tbias'`population'`network'"' == "" ///
		& `multiple' == 0 & `lags' == 0) {
		local bc
	}
	else {
		_rf_parse_bc, family(`family') `analytical' `jackknife' `ape' `ss1' `ss2' `js' `sj' `jj' `double' ///
			multiple(`multiple') `individuals' `time' lags(`lags') ibias(`ibias') tbias(`tbias') ///
			population(`population') `network' weight(`weight') separation(`separation') g(`G') ///
			ivars(`all_ivars') intercepts(`intercepts') numslopes(`num_slopes') isnoabsorb(`is_noabsorb') ///
			nx(`: word count `indepvars'')
		local bc `s(bc)'
		foreach k in structure effects which ibias tbias lags variant multiple perm split ivar tvar tdelta population ///
			title title1 title2 title3 {
			local bc_`k' `"`s(`k')'"'
		}
	}

	if ("`family'" == "poisson" & !`drop_singletons' & `verbose' > -1) {
		di as err "warning: keeping singleton groups will keep fixed effects that cause separation"
	}

	if (`"`wildboot'"' != "") {
		if ("`bc'" != "" | `is_tagsep') {
			di as err "wildboot() cannot be combined with bias correction, ape, or tagsep()"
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

// --------------------------------------------------------------------------
// Sample
// --------------------------------------------------------------------------
	* touse: if + in + weight. Missing values of the plain model variables (the dependent
	* variable first), the absorbed factors, the slopes and the cluster variables exclude an
	* observation in the plugin at -prepare- (protocol), as in fixreg.ado. With exposure() or
	* offset() the model and cluster variables are marked out here first, since the exposure
	* check runs over that sample.
	if ("`exposure'`offset'" != "") {
		local varlist `depvar' `indepvars' `base_clustervars' `base_stratavars' `tvar' `ivar' `conley_lat' `conley_lon' `wb_bc_vars'
		marksample touse, strok
	}
	else marksample touse, novarlist

	local offvar_e
	local offvar
	if ("`exposure'" != "") {
		capture assert `exposure' > 0 if `touse'
		if (_rc) {
			di as err "exposure() must be greater than zero"
			exit 459
		}
		tempvar offvar
		qui gen double `offvar' = ln(`exposure') if `touse'
		local offvar_e "ln(`exposure')"
	}
	else if ("`offset'" != "") {
		local offvar `offset'
		local offvar_e `offset'
	}
	if ("`offvar'" != "") markout `touse' `offvar'
	if (!strpos("`depvar'", ".") & !strpos("`depvar'", "#")) {
		local yvar `depvar'
	}
	else {
		fvrevar `depvar'
		local yvar `r(varlist)'
	}
	local _rf_allvars `yvar' `indepvars'
	if (!strpos("`_rf_allvars'", ".") & !strpos("`_rf_allvars'", "#")) {
		local modelvars : list uniq _rf_allvars
		local rf_markvars
	}
	else {
		_rf_model split `_rf_allvars'
		local modelvars `rf_modelvars'
	}
	if ("`rf_markvars'" != "") markout `touse' `rf_markvars'
	local nmodel : word count `modelvars'

	* Bias correction: variables the plugin reads at the prepared observations (protocol, cmd=glm
	* bc keys). Classic: the xtset panel and time variables, marked out here as logitfe does.
	* Network: one group code per absorbed term (and the time variable for lags()). multiple():
	* logitfe's permuted ids of each partition (_rf_bc_perm).
	local bcvars
	if ("`bc'" != "") {
		if ("`bc_structure'" == "classic") {
			markout `touse' `bc_ivar' `bc_tvar'
			local bcvars `bc_ivar' `bc_tvar'
		}
		else {
			if (`bc_lags' > 0) markout `touse' `bc_tvar'
			forval g = 1/`G' {
				local iv : word `g' of `all_ivars'
				local fv
				foreach v of local iv {
					if (strpos("`v'", ".")) {
						tsrevar `v'
						local v `r(varlist)'
					}
					local fv `fv' `v'
				}
				tempvar bcfe`g'
				qui egen long `bcfe`g'' = group(`fv') if `touse'
				local bcvars `bcvars' `bcfe`g''
			}
			if (`bc_lags' > 0) local bcvars `bcvars' `bc_tvar'
		}
		if (`bc_multiple' > 0) {
			local permvars
			forval r = 1/`bc_multiple' {
				forval j = 1/`=strlen("`bc_perm'")' {
					tempvar bcp`r'_`j'
					local permvars `permvars' `bcp`r'_`j''
				}
			}
			_rf_bc_perm, ivar(`bc_ivar') tvar(`bc_tvar') multiple(`bc_multiple') perm(`bc_perm') names(`permvars')
			local bcvars `bcvars' `permvars'
		}
	}
	local nbc : word count `bcvars'

	local factors `absfactors'
	foreach v in `base_clustervars' `base_stratavars' `tvar' `ivar' `wb_bc_vars' {
		if (!`: list v in factors') local factors `factors' `v'
	}
	local nfac : word count `factors'
	local nslope : word count `slopevars'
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

	local common `""threads=`threads'" "verbose=`plugin_verbose'""'
	if ("`serialio'" != "") local common `"`common' "serialio=1""'
	local abskind
	if ("`absorber'" != "") local abskind `""absorber=`absorber'""'

// --------------------------------------------------------------------------
// Prepare: factorize, drop singletons and fe-separated groups
// --------------------------------------------------------------------------
	_rf_load
	local args `""nfac=`nfac'" "nslope=`nslope'" "nmodel=`nmodel'" "absorb=`abskey'" "wtype=`wtype'" "singletons=`drop_singletons'" "family=`family'" "sep=`=cond(`sep_fe', "fe", "none")'""'
	local args `"`args' `rf_vceargs'"'
	if (`nfac' > 0) local args `"`args' "factype=`factype'""'
	if ("`wb_bc_vars'" != "") {
		local wb_clpos
		foreach v of local wb_bc_vars {
			local k : list posof "`v'" in factors
			local wb_clpos = cond("`wb_clpos'" == "", "`k'", "`wb_clpos'*`k'")
		}
		local args `"`args' "wb_cluster=`wb_clpos'""'
	}
	* No if, in, weight, exposure, offset or markout: touse is 1 everywhere and the plugin does
	* not read it
	if (`"`if'`in'`weight'`exposure'`offset'`rf_markvars'`bc'"' == "") local args `"`args' "sample=all""'

	local _rf_tmp : subinstr local indepvars "." "", count(local _rf_m1)
	local _rf_tmp : subinstr local indepvars "#" "", count(local _rf_m2)
	local _rf_m3 = (strpos("`depvar'", ".") > 0 | strpos("`depvar'", "#") > 0)
	local _rf_glm_direct = (!`hac' & "`bc'" == "" & `"`wildboot'"' == "" ///
		& "`vcetype'" != "bootstrap" & !`is_tagsep' & "`d'" == "" ///
		& "`offvar'" == "" & !`save_any_fe' & !`_rf_m1' & !`_rf_m2' & !`_rf_m3')

	if (`_rf_glm_direct') {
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
		local K_all = `nx' + 1
		local outvars
		local nout 0
		local pos_d 0
		local pos_fe 0
		local fevars
		local fevar_labels
		tempname b V doft
		matrix `b' = J(1, `K_all', 0)
		matrix `V' = J(`K_all', `K_all', 0)
		matrix `doft' = J(`num_slots', 5, 0)
		local tolstr = strtrim(string(`tolerance', "%21.17g"))
		local args `"`args' "nx=`nx'" "tol=`tolstr'" "maxiter=`maxiterations'""'
		if (`itolerance' > 0) local args `"`args' "itol=`=strtrim(string(`itolerance', "%21.17g"))'""'
		local args `"`args' "separation=`glmsep'" "guess=`guess'" "log=`=("`log'" != "nolog")'""'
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
		local args `"`args' "b=`b'" "V=`V'" "doft=`doft'" "cached=`rf_cached'""'
		local _rf_status
		_rf_load `facvars' `slopevars_r' `conley_lat' `conley_lon' `wvar' `modelvars' `touse', glm_direct `args' `common' `abskind'
		if ("`family'" == "poisson") {
			if (scalar(__rf_neg_y)) {
				di as err "`depvar' must be greater than or equal to zero"
				exit 459
			}
		}
		local num_singletons0 = scalar(__rf_prep_singletons)
		local num_fesep0 = scalar(__rf_prep_fe_separated)
		if (`verbose' > -1) {
			if ("`family'" == "poisson" & `sep_fe' & `num_singletons0' + `num_fesep0' > 0) {
				local ns = strtrim(string(`num_singletons0' + `num_fesep0', "%20.0f"))
				di as text `"(dropped `ns' observations that are either {browse "http://scorreia.com/research/singletons.pdf":singletons} or {browse "http://scorreia.com/research/separation.pdf":separated} by a fixed effect)"'
			}
			else {
				if (`num_singletons0' > 0) {
					local ns = strtrim(string(`num_singletons0', "%20.0f"))
					di as text `"(dropped `ns' {browse "http://scorreia.com/research/singletons.pdf":singleton observations})"'
				}
				if (`num_fesep0' > 0) {
					local ns = strtrim(string(`num_fesep0', "%20.0f"))
					di as text "{p 0 1 2}(dropped `ns' observations with all-zero or all-one outcomes within a fixed-effect group){p_end}"
				}
			}
		}
	}
	else {
	local _rf_token
	_rf_load `facvars' `slopevars_r' `conley_lat' `conley_lon' `wvar' `modelvars' `touse', prepare `args' `common' `abskind'
	local token `_rf_token'
	local num_singletons0 = scalar(__rf_num_singletons)
	local num_fesep0 = scalar(__rf_num_fe_separated)
	if (`verbose' > -1) {
		if ("`family'" == "poisson" & `sep_fe' & `num_singletons0' + `num_fesep0' > 0) {
			local ns = strtrim(string(`num_singletons0' + `num_fesep0', "%20.0f"))
			di as text `"(dropped `ns' observations that are either {browse "http://scorreia.com/research/singletons.pdf":singletons} or {browse "http://scorreia.com/research/separation.pdf":separated} by a fixed effect)"'
		}
		else {
			if (`num_singletons0' > 0) {
				local ns = strtrim(string(`num_singletons0', "%20.0f"))
				di as text `"(dropped `ns' {browse "http://scorreia.com/research/singletons.pdf":singleton observations})"'
			}
			if (`num_fesep0' > 0) {
				local ns = strtrim(string(`num_fesep0', "%20.0f"))
				di as text "{p 0 1 2}(dropped `ns' observations with all-zero or all-one outcomes within a fixed-effect group){p_end}"
			}
		}
	}
	if (`hac' & !`is_tagsep') _rf_hac_gaps `touse' `tvar'
	* Bias correction: N* = observations before the singleton and fe-separation drops (logitfe
	* n_orig), the finite-population factor, the panel statistics and the lags() check (logitfe)
	if ("`bc'" != "") {
		tempname bc_adj
		local N_star = scalar(__rf_N_full)
		scalar `bc_adj' = 1
		if ("`bc_population'" != "") {
			if (`bc_population' < `N_star') {
				di as err "Invalid population option: population must be a finite positive integer"
				di as err "        higher or equal than the number of original observations (`N_star')."
				exit 198
			}
			scalar `bc_adj' = (`bc_population' - `N_star') / (`bc_population' - 1)
		}
		if ("`bc_structure'" == "classic") {
			mata: _rf_bc_tstats("`bc_ivar'", "`touse'")
			if (`bc_lags' > 0 & `bc_T_min' - 1 < `bc_lags') {
				di
				di as text "Maximum possible lags for at least one group within" as res " `bc_ivar' " as text "are (" `bc_T_min' - 1 ")."
				di as err "Number of lags (`bc_lags') exceeds maximum possible lags."
				exit 198
			}
			if (`verbose' > -1) {
				version 11.2: quietly tsreport if `touse', panel
				if (r(N_gaps) != 0) {
					di as text "Warning: time variable " as res "`bc_tvar'" as text " has " as res "`r(N_gaps)'" as text " gap(s) in relevant range"
				}
			}
		}
	}
	if ("`family'" == "poisson") {
		if (scalar(__rf_neg_y)) {
			di as err "`depvar' must be greater than or equal to zero"
			exit 459
		}
	}

// --------------------------------------------------------------------------
// Regressors: expand factor variables over the final sample
// --------------------------------------------------------------------------
	local fullvarlist
	local selected
	local sent_full
	local mask
	local xvars
	if ("`indepvars'" != "") {
		fvexpand `indepvars' if `touse'
		local fullvarlist `r(varlist)'
		foreach part of local fullvarlist {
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
	local nx : word count `xvars'
	local K_all = `nx' + 1
	if ("`bc'" != "" & `nx' == 0) {
		di as err "too few variables specified"
		exit 102
	}

// --------------------------------------------------------------------------
// tagsep(): the ReLU separation check alone; tag the separated observations and exit (ppmlhdfe)
// --------------------------------------------------------------------------
	if (`is_tagsep') {
		* As ppmlhdfe, an existing variable of that exact name is replaced, unless the model uses it
		local usedvars `yvar' `xvars' `offvar' `facvars' `slopevars_r' `wvar' `depvar' `exposure' `offset'
		foreach v in `tagsep' `zvarname' {
			if (`: list v in usedvars') {
				di as err "tagsep()/zvarname(): variable `v' is used by the model"
				exit 198
			}
		}
		novarabbrev capture drop `tagsep'
		qui gen byte `tagsep' = .
		local outvars `tagsep'
		local zarg
		if ("`zvarname'" != "") {
			novarabbrev capture drop `zvarname'
			qui gen double `zvarname' = .
			local outvars `outvars' `zvarname'
			local zarg `""zsep=2""'
		}
		local nout : word count `outvars'
		local tolstr = strtrim(string(`tolerance', "%21.17g"))
		local args `""token=`token'" "nx=`nx'" "nout=`nout'" "family=`family'" "tol=`tolstr'" "maxiter=`maxiterations'""'
		if (`itolerance' > 0) local args `"`args' "itol=`=strtrim(string(`itolerance', "%21.17g"))'""'
		local args `"`args' "separation=relu" "guess=`guess'" "log=`=("`log'" != "nolog")'" "offset=`=("`offvar'" != "")'""'
		_rf_model cached `yvar' `xvars' : `modelvars'
		local args `"`args' "sepcheck=1" "sep=1" `zarg' "cached=`rf_cached'""'
		capture noisily _rf_load `yvar' `xvars' `offvar' `touse' `outvars', glm `args' `common'
		if (_rc) {
			local rc = _rc
			capture drop `outvars'
			exit `rc'
		}
		label variable `tagsep' "[fixppml: ReLU] Obs. is separated"
		format %1.0f `tagsep'
		if ("`zvarname'" != "") {
			mata: _rf_prettify_z("`zvarname'", "`touse'")
			label variable `zvarname' "[fixppml: ReLU] Certificate of separation"
			format %10.2g `zvarname'
		}
		if (`verbose' > -1) {
			local nsep = scalar(__rf_num_separated)
			local nsep_s = strtrim(string(`nsep', "%20.0f"))
			di as text "(tagged {res}`nsep_s'{txt} separated observation`=cond(`nsep' == 1, "", "s")' in {res}`tagsep'{txt}" ///
				`"`=cond("`zvarname'" != "", "; certificate of separation in {res}`zvarname'{txt}", "")')"'
			if (scalar(__rf_separation_complete) == 0) {
				di as err "warning: the ReLU separation check stopped before certifying its result; more observations may be separated"
			}
		}
		c_local rf_tagsep 1
		exit
	}

// --------------------------------------------------------------------------
// Output variables (pre-created; the plugin fills kept observations)
// --------------------------------------------------------------------------
	local outvars
	local nout 0
	local pos_d 0
	local pos_fe
	if ("`d'" != "") {
		qui gen double `d' = .
		local outvars `outvars' `d'
		local pos_d = `++nout'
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
// Estimate
// --------------------------------------------------------------------------
	tempname b V doft
	matrix `b' = J(1, `K_all', 0)
	matrix `V' = J(`K_all', `K_all', 0)
	matrix `doft' = J(`num_slots', 5, 0)
	local tolstr = strtrim(string(`tolerance', "%21.17g"))
	local args `""token=`token'" "nx=`nx'" "nout=`nout'" "family=`family'" "tol=`tolstr'" "maxiter=`maxiterations'""'
	if (`itolerance' > 0) local args `"`args' "itol=`=strtrim(string(`itolerance', "%21.17g"))'""'
	local args `"`args' "separation=`glmsep'" "guess=`guess'" "log=`=("`log'" != "nolog")'" "offset=`=("`offvar'" != "")'""'
	_rf_model cached `yvar' `xvars' : `modelvars'
	local args `"`args' "d=`pos_d'" "fe=`pos_fe'" "b=`b'" "V=`V'" "doft=`doft'" "cached=`rf_cached'""'
	if ("`bc'" != "") {
		* bias correction / APEs (protocol: cmd=glm, bias-correction keys)
		tempname b0 b2 V2
		matrix `b0' = J(1, `K_all', 0)
		matrix `b2' = J(1, `nx', 0)
		matrix `V2' = J(`nx', `nx', 0)
		local args `"`args' "bc=`bc'" "structure=`bc_structure'" "which=`bc_which'" "lags=`bc_lags'""'
		local args `"`args' "adj=`=strtrim(string(`bc_adj', "%21.17g"))'" "nbc=`nbc'" "b0=`b0'" "b2=`b2'" "V2=`V2'""'
		if ("`bc_structure'" == "classic") {
			local args `"`args' "effects=`bc_effects'" "tdelta=`=strtrim(string(`bc_tdelta', "%21.17g"))'""'
		}
		if ("`bc'" == "jackknife") {
			* names of the sent regressors, for subpanel error messages
			local xnames : subinstr local sent_full " " ",", all
			local args `"`args' "jk=`bc_variant'" "xnames=`xnames'""'
		}
		if (`bc_multiple' > 0) local args `"`args' "multiple=`bc_multiple'" "perm=`bc_perm'""'
	}
	tempname wb_cimat
	if ("`vcetype'" == "bootstrap") {
		tempname bs_b bs_bias bs_se bs_z0 bs_reps_m bs_cin bs_cip bs_cib
		local bs_mats `bs_b' `bs_bias' `bs_se' `bs_z0' `bs_reps_m' `bs_cin' `bs_cip' `bs_cib'
		local bs_keys b_bs bs_bias bs_se bs_z0 bs_reps_mat ci_normal ci_percentile ci_bc
		forval i = 1/8 {
			local m : word `i' of `bs_mats'
			local k : word `i' of `bs_keys'
			local r = cond(`i' >= 6, 2, 1)
			local fill = cond(inlist(`i', 4, 6, 7, 8), ., 0)
			matrix `m' = J(`r', `K_all', `fill')
			local args `"`args' "`k'=`m'""'
		}
	}

	if (`"`wildboot'"' != "") {
		_rf_parse_wildboot, step(hyp) spec(`"`wb_spec'"') rmat(`"`wb_rmat'"') rvec(`"`wb_rvec'"') ///
			fullnames(`"`fullvarlist' _cons"') sentmask(`"`mask' 1"') ///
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
	capture noisily _rf_load `yvar' `xvars' `offvar' `bcvars' `touse' `outvars', glm `args' `common'
	if (_rc) {
		local rc = _rc
		if ("`outvars'" != "") capture drop `outvars'
		exit `rc'
	}
	}
	local status `_rf_status'
	if (`: word count `status'' != `nx') {
		if ("`outvars'" != "") capture drop `outvars'
		di as err "`cmd': internal error: plugin returned `: word count `status'' status codes for `nx' regressors"
		exit 9999
	}

	* Collinearity notes (ppmlhdfe wording; the plugin cannot see variable names)
	if (`verbose' > -1) {
		local itol = cond(`itolerance' > 0, `itolerance', 1e-9)
		local tolfmt = string(min(1e-6, `itol' / 10), "%3.1e")
		local omitted
		forval j = 1/`nx' {
			local st : word `j' of `status'
			if (`st' == 2) {
				di as text "note: {res}`: word `j' of `selected''{txt} is probably collinear with the fixed effects (all partialled-out values are close to zero; tol =`tolfmt')"
			}
			if (`st' != 0) local omitted `omitted' `: word `j' of `sent_full''
		}
		local nom : word count `omitted'
		if (`nom') di as text "note: `nom' variable`=cond(`nom' > 1, "s", "")' omitted because of collinearity: {res}`omitted'{txt}"
	}

// --------------------------------------------------------------------------
// Post results
// --------------------------------------------------------------------------
	local colnames `fullvarlist' _cons
	* ppmlhdfe: invtokens((kept names, " _cons")), i.e. non-base, non-collinear regressors and a
	* doubled space before _cons
	local indepvars_e
	local _rf_any_omit 0
	forval j = 1/`nx' {
		if (`: word `j' of `status'' == 0) local indepvars_e `indepvars_e' `: word `j' of `selected''
		else local _rf_any_omit 1
	}
	local K_full : word count `colnames'
	if (`K_full' > `K_all') {
		tempname bf Vf
		mata: _rf_m = (strtoreal(tokens(st_local("mask"))), 1)
		mata: _rf_i = selectindex(_rf_m)
		mata: _rf_B = J(1, cols(_rf_m), 0); _rf_W = J(cols(_rf_m), cols(_rf_m), 0)
		mata: _rf_B[_rf_i] = st_matrix(st_local("b")); _rf_W[_rf_i, _rf_i] = st_matrix(st_local("V"))
		mata: st_matrix(st_local("bf"), _rf_B); st_matrix(st_local("Vf"), _rf_W)
		mata: mata drop _rf_m _rf_i _rf_B _rf_W
		local b `bf'
		local V `Vf'
	}
	local post_clusters `clustervars'
	if ("`vcetype'" == "dkraay") local post_clusters `tvar'
	local post_ncl : word count `post_clusters'
	local _rf_need_mata = (`post_ncl' > 1 | inlist("`vcetype'", "dkraay", "conley") | `hac')
	* Stata posts a V that is not positive semidefinite only when the matrix was stored by Mata, as
	* ppmlhdfe stores it; -matrix- or a plugin give "variance matrix is nonsymmetric or highly
	* singular". Skip Mata on guaranteed-PSD VCEs with r(506) fallback.
	if (`_rf_need_mata') {
		mata: st_matrix(st_local("V"), st_matrix(st_local("V")))
	}
	matrix colnames `b' = `colnames'
	matrix colnames `V' = `colnames'
	matrix rownames `V' = `colnames'
	if (!`_rf_any_omit' & `K_full' == `K_all' & !`_rf_m1' & !`_rf_m2' & !`_rf_m3') {
		local _rf_noomit 1
		local _rf_fvopt
	}
	else {
		local _rf_noomit 0
		_ms_findomitted `b' `V'
		local _rf_bn : colnames `b'
		local _rf_fvchk `depvar' `_rf_bn'
		local _rf_tmp : subinstr local _rf_fvchk "." "", count(local _rf_gfv1)
		local _rf_tmp : subinstr local _rf_fvchk "#" "", count(local _rf_gfv2)
		local _rf_fvopt = cond(`_rf_gfv1' | `_rf_gfv2', "buildfvinfo", "")
	}
	if (`_rf_need_mata') {
		ereturn post `b' `V', esample(`touse') `_rf_fvopt' depname(`depvar')
	}
	else {
		tempname _rf_bsav _rf_Vsav
		matrix `_rf_bsav' = `b'
		matrix `_rf_Vsav' = `V'
		capture ereturn post `b' `V', esample(`touse') `_rf_fvopt' depname(`depvar')
		if (_rc == 506) {
			mata: st_matrix(st_local("_rf_Vsav"), st_matrix(st_local("_rf_Vsav")))
			ereturn post `_rf_bsav' `_rf_Vsav', esample(`touse') `_rf_fvopt' depname(`depvar')
		}
		else {
			local _rf_erc = _rc
			capture matrix drop `_rf_bsav' `_rf_Vsav'
			if (`_rf_erc') exit `_rf_erc'
		}
	}

	local nsep = scalar(__rf_num_separated)
	if ("`family'" == "poisson") {
		local scalars N rank df N_hdfe N_hdfe_extended df_a df_a_initial df_a_redundant df_a_nested ///
			drop_singletons num_singletons df_m rss rmse N_full ic ic2 converged chi2 r2_p ll_0 deviance ll num_separated ///
			separation_complete
	}
	else {
		local scalars N rank ic ic2 converged ll ll_0 df_m chi2 p r2_p deviance ///
			N_hdfe N_hdfe_extended df_a df_a_initial df_a_redundant df_a_nested drop_singletons num_singletons num_separated N_full ///
			separation_complete
	}
	foreach s of local scalars {
		if ("`s'" == "N_hdfe") ereturn scalar N_hdfe = `G'
		else if ("`s'" == "N_hdfe_extended") ereturn scalar N_hdfe_extended = `num_slots'
		else if ("`s'" == "drop_singletons") ereturn scalar drop_singletons = `drop_singletons'
		else if ("`s'" == "p") ereturn scalar p = chi2tail(e(df_m), e(chi2))
		else capture ereturn scalar `s' = scalar(__rf_`s')
	}
	if (`post_ncl' > 0) {
		ereturn scalar N_clustervars = `post_ncl'
		forval i = 1/`post_ncl' {
			capture ereturn scalar N_clust`i' = scalar(__rf_N_clust`i')
		}
		capture ereturn scalar N_clust = scalar(__rf_N_clust)
	}
	if ("`vcetype'" == "dkraay") capture ereturn scalar dkraay_bw = scalar(__rf_dkraay_bw)

	if ("`d'" != "") ereturn local d `d'
	if ("`family'" == "poisson") {
		ereturn local marginsok "default"
		ereturn local marginsnotok "stdp Anscombe Cooksd Deviance Hat Likelihood Pearson Response Score Working ADJusted STAndardized STUdentized MODified"
	}
	else {
		ereturn local marginsok "default Pr"
		ereturn local marginsnotok "stdp"
	}
	ereturn local separation `separation'
	ereturn local predict `cmd'_p
	ereturn local estat_cmd fixreg_estat
	ereturn local cmdline `"`cmdline'"'
	local title = cond("`family'" == "poisson", "HDFE {help `cmd'##description:PPML} regression", "HDFE Logistic regression")
	ereturn local title "`title'"
	ereturn local chi2type "Wald"
	* e(vce) and e(vcetype): ppmlhdfe (robust, cluster), logit (oim), reghdfe (dkraay), regress
	* (hc2, hc3), ivreghdfe's strings for the kernel options; crv3 and conley are fixreg's
	if (`hac') {
		_rf_hac_post, hac(1) kernel(`hac_kernel') tvar(`tvar') ivar(`xtivar') robust(`hac_robust') ///
			clustvar(`clustvar_e') clusters(`clustervars') kiefer(`hac_kiefer') psd(`hac_psd') bwchoice(`_rf_bwchoice')
		ereturn local vce `rf_vcestr'
		if ("`rf_vcetype'" != "") ereturn local vcetype `rf_vcetype'
		ereturn local hacsubtitleV "`rf_hacV'"
		if ("`rf_hacV2'" != "") ereturn local hacsubtitleV2 "`rf_hacV2'"
		if ("`rf_vcetype'" == "Robust") ereturn local title3 "Statistics robust to heteroskedasticity"
		else ereturn local title3 "Statistics robust to autocorrelation"
	}
	else {
		if ("`family'" == "logit") {
			ereturn local vce = cond("`vcetype'" == "unadjusted", "oim", "`vcetype'")
		}
		else {
			ereturn local vce `vcetype'
		}
		if inlist("`vcetype'", "robust", "cluster", "dkraay") ereturn local vcetype Robust
		if inlist("`vcetype'", "hc2", "hc3") ereturn local vcetype = "Robust " + upper("`vcetype'")
		if ("`vcetype'" == "crv3") ereturn local vcetype CRV3
		if ("`vcetype'" == "conley") ereturn local vcetype Conley
		if ("`vcetype'" == "bootstrap") ereturn local vcetype Bootstrap
		if ((`post_ncl' > 0 & "`vcetype'" != "bootstrap") | "`vcetype'" == "conley") {
			ereturn local title3 "Statistics robust to heteroskedasticity"
		}
		if ("`vcetype'" == "dkraay") ereturn local title4 "and autocorrelation (Driscoll-Kraay)"
		if ("`vcetype'" == "conley") ereturn local title4 "and spatial correlation (Conley)"
	}
	if (`post_ncl' > 0) {
		forval i = 1/`post_ncl' {
			ereturn local clustvar`i' `: word `i' of `post_clusters''
		}
		ereturn local clustvar `post_clusters'
	}
	if ("`vcetype'" == "conley") _rf_conley_post, lat(`conley_lat') lon(`conley_lon') pixel(`conley_pixel') distance(`conley_distance')
	ereturn local depvar `depvar'
	if (!`is_noabsorb') ereturn local title2 "Absorbing `G' HDFE group`=cond(`G' == 1, "", "s")'"
	ereturn local footnote _rf_footnote
	ereturn local extended_absvars `"`extended_absvars'"'
	ereturn local absvars `"`absvars'"'
	ereturn local dofmethod "pairwise clusters continuous"
	ereturn local offset "`offvar_e'"
	if ("`weight'" != "") {
		ereturn local wexp "= `wvar'"
		ereturn local wtype `weight'
	}
	ereturn local cmd `cmd'
	if (`is_noabsorb') {
		ereturn local title = cond("`family'" == "poisson", "PPML regression", "Logistic regression")
	}

	ereturn matrix dof_table = `doft'
	mata: st_global("e(indepvars)", invtokens((tokens(st_local("indepvars_e")), " _cons"))); st_matrixrowstripe("e(dof_table)", (J(`num_slots', 1, ""), tokens(st_local("dof_rownames"))')); st_matrixcolstripe("e(dof_table)", (J(5, 1, ""), ("Categories" \ "Redundant" \ "Num Coefs" \ "Exact?" \ "Nested?")))

	* Bias correction and APEs: e(b) holds the corrected coefficients (uncorrected with ape),
	* e(V) the uncorrected variance (logitfe); e(b0) the uncorrected coefficients; e(b2)/e(V2) the APEs
	if ("`bc'" != "") {
		mata: _rf_bc_expand("`b0'", "`b2'", "`V2'", "`mask'")
		ereturn matrix b0 = `b0'
		ereturn matrix b2 = `b2'
		ereturn matrix V2 = `V2'
		ereturn scalar fpc = scalar(`bc_adj')
		if ("`bc_structure'" == "classic") {
			ereturn scalar N_group = `bc_N_group'
			ereturn scalar T_min = `bc_T_min'
			ereturn scalar T_avg = `bc_T_avg'
			ereturn scalar T_max = `bc_T_max'
		}
		if (`bc_multiple' > 0) ereturn scalar multiple = `bc_multiple'
		capture confirm scalar __rf_bc_nfits
		if (!_rc) {
			if (scalar(__rf_bc_nfits) > 0) ereturn scalar N_subpanels = scalar(__rf_bc_nfits)
		}
		ereturn local bias = cond("`bc'" == "ape", "none", "`bc'")
		if ("`bc'" == "jackknife") ereturn local jackknife `bc_variant'
		if ("`bc'" == "analytical") ereturn local lags `bc_lags'
		if ("`bc_ibias'" != "") {
			ereturn local ibias `bc_ibias'
			ereturn local tbias `bc_tbias'
		}
		ereturn local structure `bc_structure'
		if ("`bc_split'" != "") ereturn local split `bc_split'
		ereturn local id `bc_ivar'
		ereturn local time `bc_tvar'
		foreach t in title title1 title2 title3 {
			ereturn local bc`t' `"`bc_`t''"'
		}
	}
	if ("`vcetype'" == "bootstrap") {
		_rf_bs_post, b_bs(`bs_b') bias(`bs_bias') se(`bs_se') z0(`bs_z0') reps(`bs_reps_m') ///
			cin(`bs_cin') cip(`bs_cip') cib(`bs_cib') mask(`mask') ///
			kfull(`K_full') kall(`K_all') repcons(1) strata(`stratavars') seed(`bs_seed')
	}

	if (`"`wildboot'"' != "") {
		_rf_wb_post, level(`wb_level') bootcluster(`wb_bootcluster') cimat(`wb_cimat') savet(`wb_savet') ///
			method(`_rf_wb_method') boottype(`_rf_wb_boottype') weights(`_rf_wb_weights') ///
			pvaltype(`_rf_wb_pvaltype') stattype(`_rf_wb_stattype')
	}

	if ("`d'" != "") label variable `d' "Sum of fixed effects"
	local i 0
	foreach t of local fevars {
		local ++i
		local lab : word `i' of `fevar_labels'
		label variable `t' `"`lab'"'
	}
	* Display and fast-cleanup flags for the caller
	c_local rf_display `eform' `or' `header' `table' `footnote' `diopts' `=cond(`_rf_noomit', "noomit", "")'
	c_local _rf_fast_clean `=("`family'" == "poisson" & `_rf_glm_direct' & inlist("`vcetype'", "robust", "cluster") & `post_ncl' <= 1)'
	c_local _rf_clean_cl `=(`post_ncl' == 1)'
end


program PostScalar, eclass
	args name
	capture confirm scalar __rf_`name'
	if (!_rc) ereturn scalar `name' = scalar(__rf_`name')
end


* 2.rep78 -> 2bn.rep78 ; 2.rep78#1b.foreign -> 2bn.rep78#1bn.foreign (as ms_expand_varlist; same as fixreg.ado)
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


mata:
// ppmlhdfe's prettify_z(): rescale the certificate of separation by the mode of round(1e6 z) over
// z > 0 (first of the most frequent values in ascending order), when the factor is in [0.01, 100]
void _rf_prettify_z(string scalar zvar, string scalar touse)
{
	real colvector z, zz
	real scalar i, j, n, best, nbest, f

	st_view(z, ., zvar, touse)
	zz = sort(round(1e6 :* select(z, z :> 0)), 1)
	n = rows(zz)
	if (!n) return
	best = 1
	nbest = 0
	for (i = 1; i <= n; i = j + 1) {
		j = i
		while (j < n) {
			if (zz[j + 1] != zz[i]) break
			j++
		}
		if (j - i + 1 > nbest) {
			nbest = j - i + 1
			best = i
		}
	}
	f = 1e6 / zz[best]
	if (0.01 <= f & f <= 100) z[., .] = z :* f
}

// Panel statistics of the estimation sample (logitfe: e(N_group), e(T_min), e(T_avg) = N/N_group,
// e(T_max)) into the caller's locals bc_N_group, bc_T_min, bc_T_avg, bc_T_max
void _rf_bc_tstats(string scalar ivar, string scalar touse)
{
	real colvector id, c
	real matrix info

	id = sort(st_data(., ivar, touse), 1)
	info = panelsetup(id, 1)
	c = info[., 2] - info[., 1] :+ 1
	st_local("bc_N_group", strofreal(rows(c), "%21.0g"))
	st_local("bc_T_min", strofreal(min(c), "%21.0g"))
	st_local("bc_T_max", strofreal(max(c), "%21.0g"))
	st_local("bc_T_avg", strofreal(rows(id) / rows(c), "%21.17g"))
}

// e(b0), e(b2), e(V2): the plugin's matrices over the sent regressors, expanded to every term of
// fullvarlist (mask: 1 = sent) with zeros for base and omitted terms, and e(b)'s column names
void _rf_bc_expand(string scalar b0, string scalar b2, string scalar V2, string scalar mask)
{
	real rowvector m, i
	real matrix B0, B2, W2
	string matrix stripe
	real scalar k

	m = strtoreal(tokens(mask))
	k = cols(m)
	i = selectindex(m)
	stripe = st_matrixcolstripe("e(b)")
	B0 = J(1, k + 1, 0)
	B0[(i, k + 1)] = st_matrix(b0)
	B2 = J(1, k, 0)
	B2[i] = st_matrix(b2)
	W2 = J(k, k, 0)
	W2[i, i] = st_matrix(V2)
	st_matrix(b0, B0)
	st_matrixcolstripe(b0, stripe)
	st_matrix(b2, B2)
	st_matrixcolstripe(b2, stripe[1::k, .])
	st_matrix(V2, W2)
	st_matrixcolstripe(V2, stripe[1::k, .])
	st_matrixrowstripe(V2, stripe[1::k, .])
}
end
