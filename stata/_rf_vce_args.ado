*! version 0.5.1  fixreg: the variance-estimator keys of -prepare- (PROTOCOL.md, "Variance estimators")
* Usage: _rf_vce_args, factors(prepare's factor list) vcetype() [clustervars() tvar() ivar() tdelta()
*            dkraay_bw() hac(0|1) kernelkey() bw() kiefer(0|1) psd() lat() lon() cutoff() pixel()
*            distance() stratavars() bsreps() bsseed() bslevel()]
* c_local rf_vceargs: the quoted key=value arguments; tvar/ivar/cluster/strata positions refer to factors()
program _rf_vce_args
	version 16
	syntax, vcetype(string) [factors(string) clustervars(string) tvar(string) ivar(string) ///
		tdelta(string) dkraay_bw(string) hac(integer 0) kernelkey(string) bw(string) kiefer(integer 0) ///
		psd(string) lat(string) lon(string) cutoff(string) pixel(string) distance(string) ///
		stratavars(string) bsreps(string) bsseed(string) bslevel(string)]

	local args `""vce=`vcetype'""'
	if inlist("`vcetype'", "cluster", "crv3") | ("`vcetype'" == "bootstrap" & `"`clustervars'"' != "") {
		* dimensions separated by ";", each f1*f2 (1-based factor positions)
		EncodeDims "`clustervars'" "`factors'"
		local args `"`args' "cluster=`rf_encdims'""'
	}
	if ("`vcetype'" == "bootstrap") {
		if (`"`stratavars'"' != "") {
			EncodeDims "`stratavars'" "`factors'"
			local args `"`args' "strata=`rf_encdims'""'
		}
		if (`"`bsreps'"' != "") local args `"`args' "bs_reps=`bsreps'""'
		if (`"`bsseed'"' != "") local args `"`args' "bs_seed=`bsseed'""'
		if (`"`bslevel'"' != "") local args `"`args' "bs_level=`bslevel'""'
	}
	if ("`tvar'" != "") {
		local k : list posof "`tvar'" in factors
		local td = strtrim(string(`tdelta', "%21.17g"))
		local args `"`args' "tvar=`k'" "tdelta=`td'""'
	}
	if ("`ivar'" != "") {
		local k : list posof "`ivar'" in factors
		local args `"`args' "ivar=`k'""'
	}
	if ("`vcetype'" == "dkraay" & "`dkraay_bw'" != "") local args `"`args' "dkbw=`dkraay_bw'""'
	if (`hac') {
		if (`kiefer') local args `"`args' "kiefer=1" "kernel=truncated""'
		else local args `"`args' "kernel=`kernelkey'" "bw=`bw'""'
		local args `"`args' "psd=`psd'""'
	}
	if ("`vcetype'" == "conley") {
		local args `"`args' "ncoord=2" "pixel=`pixel'" "distance=`distance'""'
		if ("`cutoff'" != "") local args `"`args' "cutoff=`cutoff'""'
	}
	c_local rf_vceargs `"`args'"'
end

program EncodeDims
	args dimlist factors
	local key
	foreach dim of local dimlist {
		local parts : subinstr local dim "#" " ", all
		local dpos
		foreach v of local parts {
			local k : list posof "`v'" in factors
			local dpos = cond("`dpos'" == "", "`k'", "`dpos'*`k'")
		}
		local key = cond("`key'" == "", "`dpos'", "`key';`dpos'")
	}
	c_local rf_encdims `"`key'"'
end
