*! version 0.6.0  fixppml: Poisson pseudo-maximum likelihood with high-dimensional fixed effects (Rust plugin)
*! Syntax, defaults, messages, display and e() mirror ppmlhdfe 2.3.3 (Correia, Guimaraes, Zylkin).
program define fixppml, eclass
	version 16
	if replay() {
		if (`"`e(cmd)'"' != "fixppml") error 301
		_rf_glm_replay `0'
		exit
	}
	local rf_display
	local rf_tagsep 0
	local _rf_fast_clean 0
	local _rf_clean_cl 0
	capture noisily _rf_glm poisson `0'
	local rc = _rc
	if (!`_rf_fast_clean' | `rc') {
		mata: st_local("rf_scalars", invtokens(st_dir("global", "numscalar", "__rf_*")'))
		if (`"`rf_scalars'"' != "") scalar drop `rf_scalars'
	}
	else {
		scalar drop __rf_N __rf_N_full __rf_num_singletons __rf_num_fe_separated __rf_neg_y ///
			__rf_prep_singletons __rf_prep_fe_separated __rf_rank __rf_df __rf_rss __rf_rmse ///
			__rf_df_m __rf_ll __rf_ll_0 __rf_r2_p __rf_deviance __rf_chi2 __rf_converged ///
			__rf_ic __rf_ic2 __rf_num_separated __rf_separation_complete ///
			__rf_df_a __rf_df_a_initial __rf_df_a_redundant __rf_df_a_nested
		if (`_rf_clean_cl') scalar drop __rf_N_clust __rf_N_clustervars __rf_N_clust1
	}
	if (`rc') exit `rc'
	* tagsep(): separation check only, nothing estimated or posted (as ppmlhdfe)
	if (`rf_tagsep') exit
	_rf_glm_replay, `rf_display'
end
