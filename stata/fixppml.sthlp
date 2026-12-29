{smcl}
{* *! version 0.6.4}{...}
{vieweralsosee "ppmlhdfe" "help ppmlhdfe"}{...}
{vieweralsosee "fixreg" "help fixreg"}{...}
{vieweralsosee "fixlogit" "help fixlogit"}{...}
{vieweralsosee "[R] poisson" "help poisson"}{...}
{viewerjumpto "Syntax" "fixppml##syntax"}{...}
{viewerjumpto "Description" "fixppml##description"}{...}
{viewerjumpto "Options" "fixppml##options"}{...}
{viewerjumpto "Accepted but ignored, and unsupported options" "fixppml##ignored"}{...}
{viewerjumpto "Differences from ppmlhdfe" "fixppml##differences"}{...}
{viewerjumpto "Postestimation" "fixppml##postestimation"}{...}
{viewerjumpto "Examples" "fixppml##examples"}{...}
{viewerjumpto "Stored results" "fixppml##results"}{...}
{viewerjumpto "Author" "fixppml##author"}{...}
{title:Title}

{p2colset 5 17 19 2}{...}
{p2col :{cmd:fixppml} {hline 2}}Poisson pseudo-maximum likelihood with multiple high-dimensional fixed effects (compiled plugin){p_end}
{p2colreset}{...}


{marker syntax}{...}
{title:Syntax}

{p 8 15 2}{cmd:fixppml}
{depvar} [{indepvars}]
{ifin} {weight}
[{cmd:,} {opth a:bsorb(fixreg##absorb:absvars)} {help fixppml##options_table:options}]
{p_end}

{pstd}
{cmd:fixppml} is a drop-in replacement for {help ppmlhdfe} 2.3.3: same syntax, same defaults, same
separation checks, same output and the same stored results, computed by a parallel compiled solver.
{it:depvar} must be nonnegative; it need not be an integer.
{it:indepvars} may contain factor variables and time-series operators; see {help fvvarlist} and {help tsvarlist}.
{cmd:fweight}s and {cmd:pweight}s are allowed; see {help weight}. The weight must be a variable.

{marker options_table}{...}
{synoptset 26 tabbed}{...}
{synopthdr}
{synoptline}
{syntab:Fixed effects}
{synopt :{opth a:bsorb(fixreg##absorb:absvars)}}categorical variables (and interactions) to absorb; same syntax as {help fixreg##absorb:fixreg}{p_end}
{synopt :{cmdab:a:bsorb(}{it:...}{cmd:,} {cmdab:save:fe)}}save every fixed effect as {it:__hdfe#__}{p_end}
{synopt :{opt noa:bsorb}}absorb only the constant (same as omitting {opt absorb()}){p_end}
{synopt :{opth d(newvar)}}save the sum of the fixed effects; required by most {help fixppml##postestimation:predict} options{p_end}
{synopt :{opt d}}save the sum of the fixed effects in {it:_ppmlhdfe_d} (overwritten if it exists){p_end}

{syntab:Model}
{synopt :{opth vce:(fixppml##vce:vcetype)}}{opt r:obust} (default), {opt cl:uster} {it:clustervars} (multi-way allowed), {opt dk:raay} [{it:#}], {opt hc2}, {opt hc3}, {opt crv3} {it:clustervars}, {opt conley} {it:latvar lonvar}[{cmd:,} {it:conley_options}], or {opt boot:strap} [{it:clustvar}][{cmd:,} {it:bs_options}]{p_end}
{synopt :{opth cl:uster(varlist)}}synonym of {cmd:vce(cluster} {it:varlist}{cmd:)}{p_end}
{synopt :{opt bw()} {opt kernel()} {opt dkraay()} {opt psd0} {opt psda}}kernel (HAC) variances, as in {help fixreg##variance:fixreg}{p_end}
{synopt :{opth exp:osure(varname)}}include ln({it:varname}) in the model with coefficient constrained to 1{p_end}
{synopt :{opth off:set(varname)}}include {it:varname} in the model with coefficient constrained to 1{p_end}
{synopt :{opt keepsin:gletons}}do not drop singleton groups (not recommended){p_end}
{synopt :{opt wild:boot(spec)}}wild score bootstrap inference ({help fixreg##wildboot:syntax and options}){p_end}

{syntab:Separation}
{synopt :{opt sep:aration(list)}}methods used to detect and drop separated observations; default {cmd:fe simplex relu}{p_end}
{synopt :{opth tagsep(newvar)}}only identify the separated observations and tag them in {it:newvar}; nothing is estimated{p_end}
{synopt :{opth zvar:name(newvar)}}with {opt tagsep()}, also save the certificate of separation{p_end}

{syntab:Optimization and performance}
{synopt :{opt tol:erance(#)}}IRLS convergence tolerance; default {cmd:1e-8}{p_end}
{synopt :{opt itol:erance(#)}}tolerance of the fixed-effects solver at the last IRLS iterations; default {cmd:1e-9}{p_end}
{synopt :{opt maxit:erations(#)}}maximum number of IRLS iterations; default {cmd:10000}{p_end}
{synopt :{opt guess(string)}}initial values: {opt simple} (default) or {opt ols}{p_end}
{synopt :{opt thr:eads(#)}}number of threads; default {cmd:0} = all logical CPUs{p_end}
{synopt :{opt serial:io}}read the data from Stata with a single thread{p_end}
{synopt :{opt v:erbose(#)}}0 (default), 1 or 2 (per-phase timings); {cmd:-1} suppresses notes{p_end}
{synopt :{opt nolog}}suppress the iteration log{p_end}

{syntab:Reporting}
{synopt :{opt ef:orm}}report exponentiated coefficients (incidence-rate ratios){p_end}
{synopt :{opt ir:r}}synonym of {opt eform}{p_end}
{synopt :{opt l:evel(#)}}set confidence level; default is {cmd:level(95)}{p_end}
{synopt :{opt nohe:ader}}suppress the header{p_end}
{synopt :{opt notab:le}}suppress the coefficient table{p_end}
{synopt :{opt nofoot:note}}suppress the table of absorbed degrees of freedom{p_end}
{synopt :{it:display_options}}see {help estimation options##display_options:[R] estimation options}{p_end}
{synoptline}
{p2colreset}{...}


{marker description}{...}
{title:Description}

{pstd}
{cmd:fixppml} fits Poisson regressions by pseudo-maximum likelihood (PPML) with any number of absorbed
fixed effects, following {cmd:ppmlhdfe} 2.3.3 (Correia, Guimar{c a~}es and Zylkin, 2020): iteratively reweighted
least squares with an inner tolerance that tightens as IRLS converges, singletons and observations separated
by a fixed effect dropped iteratively, the separation check, the same collinearity rules and messages,
robust or multi-way clustered standard errors, and the same {cmd:e()} results, so that {cmd:esttab},
{cmd:outreg2}, {cmd:margins}, {cmd:test} and {cmd:lincom} work unchanged.

{pstd}
Each IRLS step is a weighted least-squares problem; the fixed effects are partialled out by the same compiled
solver as {help fixreg}, which reuses its data structures and warm-starts across IRLS iterations. Results are
bit-for-bit identical for any number of threads.


{marker options}{...}
{title:Options}

{dlgtab:Fixed effects}

{phang}
{opt absorb(absvars)} lists the fixed effects; the syntax is that of {help fixreg##absorb:fixreg}
({it:x}, {it:x}{cmd:#}{it:y}, string variables, {it:target}{cmd:=}{it:term}, and the suboption {cmd:savefe}).
Without {opt absorb()} (or with {opt noabsorb}) only the constant is absorbed.

{phang}
{opt d(newvar)} saves the sum of the fixed effects, on the scale of the linear predictor and without the
offset, with weighted mean zero (weights: the final IRLS weights mu*w); the constant {cmd:_cons} carries the
mean. Hence ln(mu) = xb + d, where xb includes {cmd:_cons} and the offset. {opt d} without a name uses
{it:_ppmlhdfe_d}. Saved fixed effects ({it:target}{cmd:=} or {cmd:savefe}) add up to d.

{marker vce}{...}
{dlgtab:Model}

{phang}
{opt vce(vcetype)}: {opt r:obust} (Huber/White, with small-sample factor N/(N-1)) is the default;
{cmd:vce(unadjusted)} is treated as {cmd:robust}, as in {cmd:ppmlhdfe}. {opt cl:uster} {it:clustervars} gives
cluster-robust errors (factor G/(G-1), G = smallest number of clusters); several cluster variables give
multi-way clustering with the Cameron-Gelbach-Miller adjustment when the variance matrix is not positive
semidefinite. Cluster variables may be interactions ({it:exporter#importer}) and string variables.

{phang}
The other variance estimators of {help fixreg##variance:fixreg} are available as {it:fixreg extensions}
({cmd:ppmlhdfe} has none of them), with the same syntax, applied to the scores of the final IRLS iteration
(working residuals and weights): {opt vce(dkraay [#])} ({cmd:reghdfe}'s Driscoll-Kraay formula with the
asymptotic factor T/(T-1)); the {cmd:ivreghdfe} kernel options {opt bw()}, {opt kernel()}, {opt dkraay(#)},
{opt psd0} and {opt psda} (always HAC, since PPML errors are robust, so {opt kiefer} is not allowed; factor
N/(N-1), or G/(G-1) with clustering); {opt vce(hc2)} and {opt vce(hc3)} (leverage of the IRLS-weighted design
including the fixed effects, no factor); {opt vce(crv3 clustervars)} (leave-one-cluster-out refits, factor
G/(G-1); the jackknifed {cmd:_cons} is the linearized one); {opt vce(conley ...)} ({cmd:fixest}'s Conley
variance, factor N/(N-1)); and {opt vce(bootstrap} [{it:clustvar}][{cmd:,} {it:bs_options}]{cmd:)}
(nonparametric pairs or one-way cluster bootstrap, see {help fixreg##variance:fixreg}; stores
{cmd:e(b_bs)}, {cmd:e(ci_*)} for {cmd:estat bootstrap}). The header adds the lines of {cmd:fixreg}.

{phang}
{opt exposure(varname)} and {opt offset(varname)} add ln({it:varname}) or {it:varname} to the linear
predictor with coefficient 1. The exposure must be positive. Only one of them may be specified.

{phang}
{opt keepsingletons} keeps singleton groups (and, as in {cmd:ppmlhdfe}, disables the {cmd:fe} separation rule);
a warning is printed.

{phang}
{opt wildboot(spec[, wb_options])} computes the wild score bootstrap (or heteroskedastic score bootstrap when
unclustered); see {help fixreg##wildboot:fixreg} for option syntax and stored {cmd:e(wb_*)} results. Mutually
exclusive with {opt tagsep()}.

{marker separation}{...}
{dlgtab:Separation}

{phang}
{opt separation(list)} chooses the methods used to detect observations whose mean is zero at the
pseudo-maximum (separated observations), which are dropped before estimation (Correia, Guimar{c a~}es and Zylkin, 2019):

{phang2}{cmd:fe}: drop fixed-effect groups whose outcome is always zero (iterated with the singleton check);{p_end}
{phang2}{cmd:relu}: drop every other separated observation, and only those: each one is verified by a certificate of
separation before it is dropped (aliases {cmd:ir} and {cmd:simplex}; see {help fixppml##differences:differences});{p_end}
{phang2}{cmd:mu}: drop observations with y = 0 whose fitted mean falls below a tolerance during IRLS. This is
{cmd:ppmlhdfe}'s rule of thumb, not a proof: it can also drop observations that are not separated. It is
therefore used only without {cmd:relu}, which already drops every separated observation.{p_end}

{pmore}
{cmd:default} (also {cmd:def}, {cmd:standard}, {cmd:auto}, {cmd:on}) means {cmd:fe simplex relu};
{cmd:all} (or {cmd:full}) means {cmd:fe relu simplex mu}; {cmd:none} (or {cmd:no}, {cmd:off}) disables the checks.
The number of separated observations is reported in the output and in {cmd:e(num_separated)}.

{phang}
{opt tagsep(newvar)} runs the separation check instead of the regression, as {cmd:ppmlhdfe}'s
{opt tagsep()} does, and ignores {cmd:separation()}. After singletons are dropped, observations in
fixed-effect groups whose outcome is always zero and the observations with a certificate of separation are removed,
until the rest of the sample is shown to be free of separation. {it:newvar} (byte) is 1 for separated
observations, 0 for the other observations of the sample after the initial singleton drop, and missing
elsewhere, including those singletons. Observations that become singletons once separated observations are
removed are coded by whether they are separated: 1 if the outcome is zero (a zero-outcome singleton is
separated by its own fixed effect), 0 otherwise; the regression would drop both. Nothing is estimated and
no {cmd:e()} results are posted. An existing variable
named {it:newvar} is replaced (as {cmd:ppmlhdfe} does), unless the model uses it. A warning is printed if the
check could not be completed.

{phang}
{opt zvarname(newvar)} (requires {opt tagsep()}) also saves the certificate of separation z (double): z > 0
on separated observations and 0 elsewhere in the sample. Observations in fixed-effect groups whose outcome is
always zero get z = 1 (the group indicator); the other separated observations get a
combination of the regressors and fixed effects that is 0 wherever y > 0 on the sample that remains. As in
{cmd:ppmlhdfe}, z is rescaled so that its most frequent positive value is 1 when the rescaling factor is
between 0.01 and 100. Certificates are not unique, so z can differ from {cmd:ppmlhdfe}'s; the tagged
observations are what matters.

{dlgtab:Optimization and performance}

{phang}
{opt tolerance(#)}: IRLS stops when the relative change in deviance,
|dev - dev_old| / max(min(dev, dev_old), 0.1), is below {it:#}, the fixed-effects solver has reached its
final tolerance and the last step is negligible (after 50 further iterations a note reports a step that does not
become so).

{phang}
{opt itolerance(#)} sets the final tolerance of the fixed-effects solver. The solver starts at 1e-4 and tightens
the tolerance as IRLS converges, as {cmd:ppmlhdfe} does.

{phang}
{opt maxiterations(#)} caps the number of IRLS iterations; reaching it stops with error 430.

{phang}
{opt guess(simple|ols)} sets the initial values: {opt simple} uses mu = (y + mean(y))/2; {opt ols} fits a linear
regression of ln(y + mean(y)/100) with the fixed effects.

{phang}
{opt threads(#)}, {opt serialio} and {opt verbose(#)} are as in {help fixreg}. The results do not depend on
the number of threads.

{dlgtab:Reporting}

{phang}
{opt eform} and {opt irr} report exp(b) (incidence-rate ratios). Typing {cmd:fixppml} without arguments
replays the results and accepts the reporting options.


{marker ignored}{...}
{title:Accepted but ignored, and unsupported options}

{pstd}
Solver-tuning options are accepted and ignored with a note: {opt technique()}, {opt transform()},
{opt acceleration()} and {opt poolsize()}.

{pstd}
The following {cmd:ppmlhdfe} options are not available and stop with an error: {cmd:guess(variable} {it:varname}{cmd:)},
{opt r2}, {opt timeit}, and the undocumented advanced options of the
{cmd:ppmlhdfe} Mata class (e.g. {opt simplex_tol()}, {opt use_exact_solver}). {cmd:aweight}s are not allowed
(as in {cmd:ppmlhdfe}).


{marker differences}{...}
{title:Differences from ppmlhdfe}

{phang2}o {cmd:ppmlhdfe} omits a regressor whose mean is above about 10,000 times its variation within the fixed
effects, such as a date and time in milliseconds, as if they explained it. {cmd:fixppml} keeps it up to a mean of
about 5 million times that variation.{p_end}

{phang2}o {cmd:relu}, {cmd:ir} and {cmd:simplex} name the same check, which is {cmd:fixppml}'s own: the fit starts on
the whole sample, and its steps either prove that no observation is separated or point to observations whose
fitted means keep falling. Of these, only the ones with a certificate of separation (a combination of regressors
and fixed effects that is 0 wherever y > 0, up to a relative error of 1e-6, and positive on them) are
dropped.{p_end}
{phang2}o {cmd:fixppml}'s check can find separated observations that {cmd:ppmlhdfe} 2.3.x does not detect.
{cmd:fixppml} then drops them, so {cmd:e(N)}, {cmd:e(num_separated)}, {cmd:e(df)} and {cmd:e(ll)} differ from
{cmd:ppmlhdfe}'s (observations that become singletons after the drop are also dropped), and the coefficients
differ slightly. For example, on a firm panel with firm and industry-by-year fixed effects {cmd:fixppml} dropped
20 observations that {cmd:ppmlhdfe} 2.3.0 kept, also with {cmd:separation(fe simplex relu mu)}; an exact
linear program confirmed that these 20 observations are separated.{p_end}
{phang2}o Conversely, {cmd:fixppml} can keep observations that {cmd:ppmlhdfe} drops: the ReLU algorithm also accepts
observations that are only nearly separated (tolerance 1e-4). {cmd:fixppml} up to version 0.6.3 did the same, which
could drop many observations, some with y > 0, and change the coefficients.{p_end}
{phang2}o A fit goes on until its last step has also become negligible (1e-6) in the linear predictor of
every observation that is not separated, for up to 50 more iterations; a warning tells if some observation still
moved then. On nearly separated samples {cmd:ppmlhdfe}'s rule, which looks at the
deviance only, stops earlier, with errors of up to about 1e-4 in the coefficients at the default tolerance.{p_end}
{phang2}o Every fit is verified before anything is reported: the weighted totals of y and of the fitted means must
agree within every group of the fixed effects, and for every regressor. Only the maximum of the likelihood has
that property. If they do not agree (to 1e-6 at the default tolerances), {cmd:fixppml} goes on with tighter
tolerances, and stops with error r(430) if that does not help. The coefficients are checked as well: they must
be within about 1e-6 of those of the maximum, relative to the larger of the coefficient and its robust standard
error. If nearly collinear regressors do not allow that, a warning tells how accurate the coefficients and the
standard errors are. The variances of nearly collinear regressors are computed from an orthogonal basis, as
rounding errors in the usual formula can be larger than the variances; standard errors that could still be off by
more than about 1e-5 of their size come with a warning. If coefficients or standard errors can be off by more than
about 1e-4, {cmd:fixppml} stops with r(430).{p_end}
{phang2}o If two regressors are nearly identical, and only their difference separates some observations, a
certificate can be beyond double precision. {cmd:fixppml} then keeps these observations, sets
{cmd:e(separation_complete)} to 0 and prints a note: N counts them, which can make the standard errors too small.
The note can also appear for a sample without separated observations.{p_end}
{phang2}o {cmd:fixppml}, like {cmd:ppmlhdfe}, does not let fitted means fall below 2e-14 standard deviations of y.
Where a regressor has huge values at such observations, that alone can change the estimates, and above all
the standard errors. {cmd:fixppml} finds these cases and goes on with a bound of 1e-20.{p_end}
{phang2}o {cmd:e(ic)} (IRLS iterations) can differ by a few iterations: {cmd:ppmlhdfe}'s stopping rule also
looks at the realized accuracy of its iterative solver, whereas {cmd:fixppml} uses the requested inner
tolerance. {cmd:e(ic2)} counts the iterations of {cmd:fixppml}'s solver, which differ from {cmd:ppmlhdfe}'s.{p_end}
{phang2}o {opt d()}: {cmd:fixppml}'s d is the exact sum of fixed effects of the final IRLS step: it is constant
within fixed-effect groups and the fitted means satisfy the first-order conditions sum(y - mu) = 0 within every
group. {cmd:ppmlhdfe} computes d from the working variable of the previous IRLS iteration, so its d (and the
{cmd:predict} statistics built on it) can differ from {cmd:fixppml}'s by about the square root of
{opt tolerance()}, more at observations with tiny fitted means, and by much more in badly fitting models with
a large {opt offset()}. The coefficients are not affected.{p_end}
{phang2}o Saved fixed effects ({it:target}{cmd:=} and {cmd:savefe}) are normalized: every intercept fixed effect
other than the first (the one with the most categories) has a weighted mean of zero, and the first absorbs the
shift. Only their sum (d) is unique.{p_end}
{phang2}o {cmd:e(title)} links to this help file; {cmd:e(footnote)} is {cmd:_rf_footnote};
{cmd:e(estat_cmd)} is {cmd:fixreg_estat} ({cmd:ppmlhdfe}'s is {cmd:reghdfe5_estat}); both provide
{cmd:estat summarize}, {cmd:estat vce} and {cmd:estat ic} (with e(df_m) + 1 parameters).{p_end}
{phang2}o String variables are allowed inside fixed-effect and cluster interactions.{p_end}
{phang2}o {opt zvarname()} without {opt tagsep()} is an error ({cmd:ppmlhdfe} ignores it). With {opt tagsep()},
the variables are labeled {cmd:[fixppml: separation]} ...; {opt r2} (the verification regression of the certificate) is
not available.{p_end}


{marker postestimation}{...}
{title:Postestimation}

{p 8 16 2}{cmd:predict} {newvar} {ifin} [{cmd:,} {it:statistic}]{p_end}

{synoptset 16}{...}
{synopthdr:statistic}
{synoptline}
{synopt :{opt mu}}predicted mean, exp(xb + d); the default{p_end}
{synopt :{opt xb}}linear prediction without the fixed effects (includes {cmd:_cons} and the offset){p_end}
{synopt :{opt xbd}}xb + d{p_end}
{synopt :{opt eta}}same as {opt xbd}{p_end}
{synopt :{opt d}}sum of the fixed effects{p_end}
{synopt :{opt stdp}}standard error of xb{p_end}
{synopt :{opt dev:iance}}deviance residual, 2[y ln(y/mu) - (y - mu)]{p_end}
{synopt :{opt r:esponse}}y - mu{p_end}
{synopt :{opt p:earson}}(y - mu)/sqrt(mu){p_end}
{synopt :{opt a:nscombe}}Anscombe residual, 1.5(y^(2/3) - mu^(2/3))/mu^(1/6){p_end}
{synopt :{opt sc:ores}}score, y - mu{p_end}
{synopt :{opt w:orking}}working residual, (y - mu)/mu{p_end}
{synoptline}

{pstd}
All statistics except {opt xb} and {opt stdp} require {opt d()} when fixed effects are absorbed.
{opt cooksd}, {opt hat} and {opt likelihood} are not implemented (error 198), as in {cmd:ppmlhdfe}.
{help test}, {help lincom}, {help nlcom}, {help estimates} and {help margins} work as after {cmd:poisson}.
{cmd:estat summarize}, {cmd:estat vce} and {cmd:estat ic} work as after {cmd:ppmlhdfe}.


{marker examples}{...}
{title:Examples}

{phang2}{cmd:. sysuse auto, clear}{p_end}
{phang2}{cmd:. fixppml price weight gear length, absorb(turn trunk)}{p_end}
{phang2}{cmd:. fixppml price weight gear length, absorb(turn) exposure(mpg) irr d(dhat)}{p_end}
{phang2}{cmd:. predict double muhat, mu}{p_end}
{phang2}{cmd:. webuse nlswork, clear}{p_end}
{phang2}{cmd:. fixppml hours age ttl_exp tenure, absorb(idcode year occ_code) vce(cluster idcode)}{p_end}
{phang2}{cmd:. fixppml hours age ttl_exp, absorb(fe1=idcode fe2=year) d(dsum) threads(8)}{p_end}
{phang2}{cmd:. fixppml hours age ttl_exp tenure, absorb(idcode year) vce(cluster idcode) wildboot(tenure = 0, reps(499) seed(7))}{p_end}
{phang2}{cmd:. fixppml hours age ttl_exp tenure, absorb(idcode year) vce(bootstrap idcode, reps(99) seed(7))}{p_end}


{marker results}{...}
{title:Stored results}

{pstd}
{cmd:fixppml} stores the following in {cmd:e()}:

{synoptset 24 tabbed}{...}
{p2col 5 24 28 2: Scalars}{p_end}
{synopt:{cmd:e(N)}}number of observations{p_end}
{synopt:{cmd:e(N_full)}}number of observations, including dropped singleton and separated observations{p_end}
{synopt:{cmd:e(num_singletons)}}number of dropped singleton observations (including those separated by the {cmd:fe} rule){p_end}
{synopt:{cmd:e(num_separated)}}number of observations dropped by the {cmd:relu}/{cmd:mu} separation checks{p_end}
{synopt:{cmd:e(separation_complete)}}1 if every requested separation check finished; 0 if it could not be settled
whether some observations are separated (a note is printed); these are kept in the sample{p_end}
{synopt:{cmd:e(drop_singletons)}}1 if singletons were dropped{p_end}
{synopt:{cmd:e(rank)}}rank of e(V){p_end}
{synopt:{cmd:e(df)}}residual degrees of freedom{p_end}
{synopt:{cmd:e(df_m)}}model degrees of freedom{p_end}
{synopt:{cmd:e(df_a)}}degrees of freedom absorbed by the fixed effects{p_end}
{synopt:{cmd:e(df_a_initial)}}number of fixed-effect categories{p_end}
{synopt:{cmd:e(df_a_redundant)}}number of redundant fixed-effect parameters{p_end}
{synopt:{cmd:e(df_a_nested)}}number of fixed-effect parameters nested within clusters{p_end}
{synopt:{cmd:e(N_hdfe)}}number of absorbed terms{p_end}
{synopt:{cmd:e(N_hdfe_extended)}}number of absorbed coefficient slots (intercepts and slopes){p_end}
{synopt:{cmd:e(rss)}}residual sum of squares of the final weighted least-squares step{p_end}
{synopt:{cmd:e(rmse)}}root mean squared error of the final weighted least-squares step{p_end}
{synopt:{cmd:e(chi2)}}Wald chi-squared statistic{p_end}
{synopt:{cmd:e(r2_p)}}pseudo R-squared, 1 - ll/ll_0{p_end}
{synopt:{cmd:e(ll)}}log pseudo-likelihood{p_end}
{synopt:{cmd:e(ll_0)}}log pseudo-likelihood of the constant-only model{p_end}
{synopt:{cmd:e(deviance)}}deviance{p_end}
{synopt:{cmd:e(ic)}}number of IRLS iterations{p_end}
{synopt:{cmd:e(ic2)}}number of fixed-effects solver iterations{p_end}
{synopt:{cmd:e(converged)}}1 (a fit that does not converge stops with error r(430)){p_end}
{synopt:{cmd:e(N_clust)}}number of clusters (minimum across cluster variables){p_end}
{synopt:{cmd:e(N_clust#)}}number of clusters of the #th cluster variable{p_end}
{synopt:{cmd:e(N_clustervars)}}number of cluster variables{p_end}
{synopt:{cmd:e(dkraay_bw)}, {cmd:e(bw)}, {cmd:e(conley_cutoff)}, {cmd:e(conley_pixel)}}as {help fixreg##results:fixreg}{p_end}
{synopt:{cmd:e(wb_*)} scalars, macros, and {cmd:e(wb_ci)}}wild score bootstrap results, as {help fixreg##results:fixreg}{p_end}
{synopt:{cmd:e(N_reps)}, {cmd:e(b_bs)}, {cmd:e(ci_*)}, ...}nonparametric bootstrap results ({cmd:vce(bootstrap)}), as {help fixreg##results:fixreg}{p_end}

{synoptset 24 tabbed}{...}
{p2col 5 24 28 2: Macros}{p_end}
{synopt:{cmd:e(cmd)}}{cmd:fixppml}{p_end}
{synopt:{cmd:e(cmdline)}}command as typed{p_end}
{synopt:{cmd:e(depvar)}}name of the dependent variable{p_end}
{synopt:{cmd:e(indepvars)}}names of the estimated regressors, plus {cmd:_cons}{p_end}
{synopt:{cmd:e(absvars)}}absorbed terms as typed{p_end}
{synopt:{cmd:e(extended_absvars)}}absorbed coefficient slots{p_end}
{synopt:{cmd:e(separation)}}separation methods used{p_end}
{synopt:{cmd:e(dofmethod)}}degrees-of-freedom adjustments used{p_end}
{synopt:{cmd:e(title)}}{cmd:HDFE PPML regression} ({cmd:PPML regression} without fixed effects){p_end}
{synopt:{cmd:e(title2)}}{cmd:Absorbing # HDFE group(s)}{p_end}
{synopt:{cmd:e(title3)}}{cmd:Statistics robust to heteroskedasticity} (clustered errors, {cmd:dkraay}, {cmd:conley}, kernels){p_end}
{synopt:{cmd:e(title4)}}second line for {cmd:dkraay} and {cmd:conley}{p_end}
{synopt:{cmd:e(vce)}}{cmd:robust}, {cmd:cluster}, {cmd:dkraay}, {cmd:hc2}, {cmd:hc3}, {cmd:crv3}, {cmd:conley}, {cmd:bootstrap}, or {cmd:ivreghdfe}'s description with a kernel{p_end}
{synopt:{cmd:e(vcetype)}}{cmd:Robust}; {cmd:Robust HC2}, {cmd:Robust HC3}, {cmd:CRV3}, {cmd:Conley}, {cmd:Bootstrap}{p_end}
{synopt:{cmd:e(kernel)}, {cmd:e(tvar)}, {cmd:e(ivar)}, {cmd:e(bwchoice)}, {cmd:e(hacsubtitleV)}, {cmd:e(hacsubtitleV2)}}kernel variances, as {help fixreg##results:fixreg}{p_end}
{synopt:{cmd:e(conley_lat)}, {cmd:e(conley_lon)}, {cmd:e(conley_distance)}}Conley coordinates and distance{p_end}
{synopt:{cmd:e(clustvar)}}cluster variables{p_end}
{synopt:{cmd:e(clustvar#)}}#th cluster variable{p_end}
{synopt:{cmd:e(chi2type)}}{cmd:Wald}{p_end}
{synopt:{cmd:e(offset)}}offset variable, or ln({it:exposure}){p_end}
{synopt:{cmd:e(d)}}name of the variable saved by {opt d()}{p_end}
{synopt:{cmd:e(wtype)}}weight type{p_end}
{synopt:{cmd:e(wexp)}}weight expression{p_end}
{synopt:{cmd:e(predict)}}{cmd:fixppml_p}{p_end}
{synopt:{cmd:e(estat_cmd)}}{cmd:fixreg_estat}{p_end}
{synopt:{cmd:e(footnote)}}{cmd:_rf_footnote}{p_end}
{synopt:{cmd:e(marginsok)}}predictions allowed by {cmd:margins}{p_end}
{synopt:{cmd:e(marginsnotok)}}predictions not allowed by {cmd:margins}{p_end}
{synopt:{cmd:e(properties)}}{cmd:b V}{p_end}

{synoptset 24 tabbed}{...}
{p2col 5 24 28 2: Matrices}{p_end}
{synopt:{cmd:e(b)}}coefficient vector{p_end}
{synopt:{cmd:e(V)}}variance-covariance matrix of the estimators{p_end}
{synopt:{cmd:e(dof_table)}}absorbed degrees of freedom: categories, redundant, coefficients, inexact, nested{p_end}

{synoptset 24 tabbed}{...}
{p2col 5 24 28 2: Functions}{p_end}
{synopt:{cmd:e(sample)}}marks the estimation sample{p_end}


{marker author}{...}
{title:Author}

{pstd}Leo Liu{break}
UTS Business School, University of Technology Sydney{break}
Sydney, Australia{break}
{browse "mailto:leo.liu@uts.edu.au":leo.liu@uts.edu.au}{break}
{browse "https://github.com/leoliu0/fixreg":github.com/leoliu0/fixreg}{p_end}

{pstd}
{cmd:fixppml} reproduces the conventions of {cmd:ppmlhdfe} by Sergio Correia, Paulo Guimar{c a~}es and Thomas Zylkin;
its predict program and displays are adapted from {cmd:ppmlhdfe} (MIT license). Please cite ppmlhdfe when
reporting results:{p_end}

{phang}Correia, S., P. Guimar{c a~}es, and T. Zylkin. 2020. Fast Poisson estimation with high-dimensional fixed effects.
{it:Stata Journal} 20(1): 95-115.{p_end}

{phang}Correia, S., P. Guimar{c a~}es, and T. Zylkin. 2019. Verifying the existence of maximum likelihood estimates for
generalized linear models. arXiv:1903.01633.{p_end}
