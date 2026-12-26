{smcl}
{* *! version 0.6.4}{...}
{vieweralsosee "reghdfe" "help reghdfe"}{...}
{vieweralsosee "fixppml" "help fixppml"}{...}
{vieweralsosee "fixlogit" "help fixlogit"}{...}
{vieweralsosee "[R] areg" "help areg"}{...}
{viewerjumpto "Syntax" "fixreg##syntax"}{...}
{viewerjumpto "Absorb syntax" "fixreg##absorb"}{...}
{viewerjumpto "Description" "fixreg##description"}{...}
{viewerjumpto "Options" "fixreg##options"}{...}
{viewerjumpto "Variance estimators" "fixreg##variance"}{...}
{viewerjumpto "Accepted but ignored, and unsupported options" "fixreg##ignored"}{...}
{viewerjumpto "Differences from reghdfe" "fixreg##differences"}{...}
{viewerjumpto "Postestimation" "fixreg##postestimation"}{...}
{viewerjumpto "Examples" "fixreg##examples"}{...}
{viewerjumpto "Stored results" "fixreg##results"}{...}
{viewerjumpto "Author" "fixreg##author"}{...}
{title:Title}

{p2colset 5 16 18 2}{...}
{p2col :{cmd:fixreg} {hline 2}}Fast linear regression with multiple high-dimensional fixed effects (compiled plugin){p_end}
{p2colreset}{...}


{marker syntax}{...}
{title:Syntax}

{p 8 15 2}{cmd:fixreg}
{depvar} [{indepvars}]
{ifin} {weight}
[{cmd:,} {opth a:bsorb(fixreg##absorb:absvars)} {help fixreg##options_table:options}]
{p_end}

{p 8 15 2}{cmd:fixreg}
{depvar} [{it:exogvars}] {cmd:(}{it:endogvars} {cmd:=} {it:instruments}{cmd:)} [{it:exogvars}]
{ifin} {weight}
[{cmd:,} {opth a:bsorb(fixreg##absorb:absvars)} {opt first} {opt ffirst} {help fixreg##options_table:options}]
{p_end}

{pstd}
{cmd:fixreg} is a drop-in replacement for {help reghdfe} 6.13.1 for linear models, and for {cmd:ivreghdfe} 1.1.4
for 2SLS: same syntax, same defaults, same output and the same stored results, computed by a parallel compiled
solver.
{it:indepvars} may contain factor variables and time-series operators; see {help fvvarlist} and {help tsvarlist}.
{cmd:fweight}s, {cmd:aweight}s and {cmd:pweight}s are allowed; see {help weight}. The weight must be a variable.
Weights more than 1e10 times smaller than the total of a group get lost in rounding, which a warning says.

{pstd}
The second form estimates two-stage least squares, as {cmd:ivreghdfe} does: the same sample, small-sample
corrections, first-stage, underidentification, weak-identification (Cragg-Donald, Kleibergen-Paap, Stock-Yogo
critical values) and overidentification (Sargan/Hansen J) statistics, and the same {cmd:e()} results.
{opt first} also reports and stores the first-stage regressions ({cmd:e(firsteqs)}); {opt ffirst} reports the
first-stage diagnostics only. {opt liml}, {opt gmm2s}, {opt cue}, {opt fuller()} and {opt kclass()} are not
supported.

{marker options_table}{...}
{synoptset 26 tabbed}{...}
{synopthdr}
{synoptline}
{syntab:Fixed effects}
{synopt :{opth a:bsorb(fixreg##absorb:absvars)}}categorical variables (and interactions/slopes) to absorb{p_end}
{synopt :{cmdab:a:bsorb(}{it:...}{cmd:,} {cmdab:save:fe)}}save every fixed effect as {it:__hdfe#__} (also {cmd:generate}){p_end}
{synopt :{cmdab:a:bsorb(}{it:...}{cmd:,} {cmd:replace)}}overwrite existing target variables{p_end}
{synopt :{opt noa:bsorb}}absorb only the constant (same as omitting {opt absorb()}){p_end}

{syntab:Model}
{synopt :{opth vce:(fixreg##vce:vcetype)}}{opt un:adjusted} (default), {opt r:obust}, {opt cl:uster} {it:clustervars} (multi-way allowed), {opt dk:raay} [{it:#}], {opt hc2}, {opt hc3}, {opt crv3} {it:clustervars}, {opt conley} {it:latvar lonvar}[{cmd:,} {it:conley_options}], or {opt boot:strap} [{it:clustvar}][{cmd:,} {it:bs_options}]{p_end}
{synopt :{opth cl:uster(varlist)}}synonym of {cmd:vce(cluster} {it:varlist}{cmd:)}{p_end}
{synopt :{opth res:iduals(newvar)}}save the regression residuals; required by several {help fixreg##postestimation:predict} options{p_end}
{synopt :{opt res:iduals}}save the residuals in {it:_reghdfe_resid} (overwritten if it exists){p_end}
{synopt :{opt nocons:tant}}do not report the constant{p_end}
{synopt :{opt keepsin:gletons}}do not drop singleton groups (not recommended){p_end}
{synopt :{opt wild:boot(spec)}}wild bootstrap inference ({help fixreg##wildboot:syntax and options}){p_end}

{syntab:Kernel (HAC) variances, as ivreghdfe}
{synopt :{opt bw(#|auto)}}kernel bandwidth; with {cmd:vce(robust)} heteroskedasticity- and autocorrelation-consistent (HAC), without it autocorrelation-consistent (AC){p_end}
{synopt :{opt kernel(string)}}kernel: {opt bar:tlett} (default), {opt par:zen}, {opt tru:ncated}, {opt thann} (Tukey-Hanning), {opt thamm} (Tukey-Hamming), {opt qs} (quadratic spectral), {opt dan:ielle}, {opt ten:t}{p_end}
{synopt :{opt dkraay(#)}}Driscoll-Kraay errors with bandwidth {it:#} (ivreghdfe: Bartlett kernel, clustering on the time variable){p_end}
{synopt :{opt kiefer}}Kiefer (1980) within-panel autocorrelation-consistent errors{p_end}
{synopt :{opt psd0}, {opt psda}}make the kernel-weighted covariance of the moments positive semidefinite{p_end}

{syntab:Degrees of freedom}
{synopt :{opth dof:adjustments(fixreg##dof:list)}}{opt all} (default), {opt none}, or any of {opt first:pair}|{opt pair:wise}, {opt cl:usters}, {opt cont:inuous}{p_end}
{synopt :{opth groupv:ar(newvar)}}save the identifier of the first mobility group{p_end}

{syntab:Optimization and performance}
{synopt :{opt tol:erance(#)}}convergence tolerance of the fixed-effects solver; default {cmd:1e-8}{p_end}
{synopt :{opt iter:ate(#)}}maximum number of solver iterations; default {cmd:16000}{p_end}
{synopt :{opt thr:eads(#)}}number of threads; default {cmd:0} = all logical CPUs{p_end}
{synopt :{opt serial:io}}read the data from Stata with a single thread{p_end}
{synopt :{opt v:erbose(#)}}0 (default), 1 or 2 (per-phase timings); {cmd:-1} suppresses the notes{p_end}
{synopt :{opt nowarn}}do not warn about {opt keepsingletons}{p_end}

{syntab:Reporting}
{synopt :{opt l:evel(#)}}set confidence level; default is {cmd:level(95)}{p_end}
{synopt :{opt nohe:ader}}suppress the header{p_end}
{synopt :{opt notab:le}}suppress the coefficient table{p_end}
{synopt :{opt nofoot:note}}suppress the table of absorbed degrees of freedom{p_end}
{synopt :{it:display_options}}see {help estimation options##display_options:[R] estimation options}{p_end}
{synoptline}
{p2colreset}{...}


{marker absorb}{...}
{title:Absorb syntax}

{p 8 15 2}{opt a:bsorb(absvar [absvar ...] [, savefe replace])}{p_end}

{pstd}
Each {it:absvar} is {cmd:[}{it:target}{cmd:=]}{it:term}, where {it:term} is one of

{p2colset 9 32 34 2}{...}
{p2col:{it:x} or {cmd:i.}{it:x}}one fixed effect per category of {it:x}{p_end}
{p2col:{it:x}{cmd:#}{it:y}[{cmd:#}{it:z}...]}one fixed effect per combination of {it:x} and {it:y} ({cmd:i.} prefixes are optional){p_end}
{p2col:{it:x}{cmd:##}{it:y}[{cmd:##}{it:z}...]}same as {it:x}{cmd:#}{it:y}[{cmd:#}{it:z}...]: the main effects are nested in the interaction (as in {cmd:reghdfe}; {cmd:e(absvars)} keeps the term as typed){p_end}
{p2col:{it:x}{cmd:#c.}{it:z}}a slope on {it:z} per category of {it:x} (no intercept){p_end}
{p2col:{it:x}{cmd:##c.}{it:z}}an intercept and a slope on {it:z} per category of {it:x}{p_end}
{p2col:{it:x}{cmd:##c.(}{it:z w}{cmd:)}}an intercept and slopes on {it:z} and {it:w} per category of {it:x}{p_end}
{p2colreset}{...}

{pstd}
If {it:z} hardly varies next to its mean, its slopes without intercepts ({it:x}{cmd:#c.}{it:z}) can be impossible to tell
from the other fixed effects. {cmd:fixreg} refuses such a model; {it:x}{cmd:##c.}{it:z} avoids the problem.

{pstd}
Categorical variables may be numeric or string; string variables may also appear inside interactions.
Slope variables must be numeric. Time-series operators are allowed ({cmd:L.}{it:x}, {cmd:c.L.}{it:z}).
Variable abbreviations are expanded.

{pstd}
{it:target}{cmd:=} saves the estimated fixed effect in the new variable {it:target}; a term with slopes also
creates {it:target}{cmd:Slope1}, {it:target}{cmd:Slope2}, .... The suboption {cmd:savefe} saves every
term ({it:__hdfe1__}, {it:__hdfe2__Slope1}, ...). Saved fixed effects are labeled {cmd:[FE]} {it:term}.
As in {cmd:reghdfe}, variables named {it:__hdfe*} are dropped at the start of every {cmd:fixreg} call.
{cmd:replace} overwrites existing target variables.


{marker description}{...}
{title:Description}

{pstd}
{cmd:fixreg} estimates linear regressions with any number of absorbed fixed effects, heterogeneous slopes,
and unadjusted, robust or multi-way clustered standard errors, following the conventions of {cmd:reghdfe}
6.13.1: the same sample (singletons are dropped iteratively), the same degrees-of-freedom corrections
({it:absorbed degrees of freedom} table), the same collinearity rules and messages, the same small-sample
corrections, and the same {cmd:e()} results, so that {cmd:esttab}, {cmd:outreg2}, {cmd:margins},
{cmd:test} and {cmd:lincom} work unchanged.

{pstd}
The fixed effects are partialled out by a compiled solver: the largest fixed effect is eliminated exactly,
and the remaining ones are solved by preconditioned conjugate gradient on cell-compressed sufficient
statistics, with all kernels parallel over observations. Results are bit-for-bit identical for any number
of threads.


{marker options}{...}
{title:Options}

{dlgtab:Fixed effects}

{phang}
{opt absorb(absvars)} lists the fixed effects; see {help fixreg##absorb:absorb syntax}.
Without {opt absorb()} (or with {opt noabsorb}) only the constant is absorbed and {cmd:fixreg} is a
plain least-squares regression. The standard errors then use the same small-sample factors as with fixed effects,
also with instrumental variables, where {cmd:ivreghdfe} uses none without {opt absorb()}.

{pmore}
A variable that the fixed effects explain is omitted: one of whose sum of squares they leave no more than 1e-9, as in
{cmd:reghdfe}. {cmd:fixreg} counts the sum of squares around the mean, and {cmd:reghdfe} around 0, so that
{cmd:reghdfe} also omits a variable whose mean is above about 30,000 times its variation within the fixed effects,
such as a date and time in milliseconds. {cmd:fixreg} keeps it up to a mean of about 5 million times that variation;
beyond that, rounding errors in the data could pass for variation. The same holds for the dependent variable, whose
coefficients are then reported as 0 with a warning. If that happens, subtract a constant from the variable.

{marker vce}{...}
{dlgtab:Model}

{phang}
{opt vce(vcetype)}: {opt un:adjusted} (also {opt ols}) is the default; {opt r:obust} gives
heteroskedasticity-robust (Huber/White) errors; {opt cl:uster} {it:clustervars} gives cluster-robust errors.
Several cluster variables give multi-way clustering (Cameron, Gelbach and Miller, 2011), including the
adjustment applied when the variance matrix is not positive semidefinite. A cluster variable may be an
interaction such as {it:firm#year}, and may be a string variable. {cmd:pweight}s imply {cmd:vce(robust)} and
cannot be combined with {cmd:vce(unadjusted)}. The time-series, leverage-based, jackknife and spatial
variances ({opt dkraay}, {opt hc2}, {opt hc3}, {opt crv3}, {opt conley}, {opt bootstrap} and the kernel options) are described
in {help fixreg##variance:Variance estimators}.

{phang}
{opt residuals(newvar)} saves the residuals; {opt residuals} without a name uses {it:_reghdfe_resid}.

{phang}
{opt noconstant} suppresses the reported constant. By default, as in {cmd:reghdfe}, {cmd:fixreg} reports a
constant (the mean of the fixed effects) whenever a fixed effect has an intercept, so that {cmd:margins} works.

{phang}
{opt keepsingletons} keeps singleton groups; they do not change the estimates but bias the standard errors.

{marker wildboot}{...}
{phang}
{opt wildboot(spec[, wb_options])} computes wild bootstrap inference (cluster WCR/WCU, MacKinnon-Nielsen-Webb
{cmd:11}/{cmd:13}/{cmd:31}/{cmd:33}, heteroskedastic {cmd:11}/{cmd:21}/{cmd:31}/{cmd:13}/{cmd:33}, IV WRE/score,
or GLM score bootstrap) for linear restrictions {it:R * beta = r} on the estimated coefficients. {it:spec} can
be a regressor name ({cmd:tenure}), an equality or linear combination ({cmd:2*x1 - x2 = 0.5}), or parenthesized
joint equations ({cmd:(x1 = 0) (x2 = 0)}). Options inside {opt wildboot()} are {opt reps(#)} (default {cmd:999}),
{opt weights(rademacher|webb|mammen|normal)} (default {cmd:rademacher}), {opt boottype(11|21|31|13|33)} (default
{cmd:11}), {opt method(auto|wild|score|wre|hetero)} (default {cmd:auto}), {opt imposenull}|{opt noimposenull}
(default imposed), {opt pvaltype(twotailed|equal|greater|less)}, {opt bootcluster(varlist)}, {opt level(#)},
{opt noci}, {opt seed(#)}, {opt tol(#)}, {opt maxiter(#)}, {opt savet(matname)}, and {opt rmat(R)} / {opt rvec(r)}.
Results are stored in {cmd:e(wb_*)} and {cmd:e(wb_ci)}.

{marker dof}{...}
{dlgtab:Degrees of freedom}

{phang}
{opt dofadjustments(list)} selects how redundant fixed-effect parameters are counted, exactly as in
{cmd:reghdfe}: {opt pairwise} counts the connected components between every pair of intercept fixed effects
({opt firstpair} only between the first two), {opt clusters} treats fixed effects nested within a cluster
variable as fully redundant, and {opt continuous} counts categories whose slope variable is constant.
{opt all} (default) is {cmd:pairwise clusters continuous}; {opt none} disables the three adjustments.

{phang}
{opt groupvar(newvar)} saves the identifier of the mobility group (connected component) between the first two
intercept fixed effects. The variable is not created when there is no such pair.

{dlgtab:Optimization and performance}

{phang}
{opt tolerance(#)} sets the convergence criterion of the solver: iterations stop when the estimated relative
error of every partialled-out variable (in the weighted sum-of-squares norm) is below {it:#}.
{opt iterate(#)} caps the number of iterations; reaching it stops with error 430.

{phang}
{opt threads(#)} sets the number of threads used by the plugin; 0 (default) uses all logical CPUs.
The results do not depend on the number of threads. On Linux, with as many threads as physical
cores, each thread is bound to its own core; the environment variable {cmd:FIXREG_PIN=0} turns this off.

{phang}
{opt serialio} reads the data from Stata with a single thread.

{phang}
{opt verbose(#)}: 1 prints solver diagnostics; 2 also prints per-phase timings; -1 suppresses notes and warnings.


{marker variance}{...}
{title:Variance estimators}

{pstd}
Each estimator follows the command that defines it in Stata; where no Stata command does, {cmd:fixreg} borrows
the definition named below (marked {it:fixreg extension}). With the kernel options and {cmd:vce(dkraay)} the data
must be {help tsset} or {help xtset}; the time variable is {cmd:_dta[_TStvar]}, the panel variable
{cmd:_dta[_TSpanel]} and the period {cmd:_dta[_TSdelta]}, read as {cmd:reghdfe} and {cmd:ivreghdfe} read them.
Observations with a missing time variable (and, with a kernel on panel data, panel variable) or coordinate are
excluded, as missing cluster variables are.

{phang}
{opt vce(dkraay [#])} (OLS: {cmd:reghdfe} 6.13.1 exactly). Driscoll-Kraay errors: the scores are summed by
period and the period sums get Bartlett weights 1 - j/{it:#} for lags j = 1, ..., {it:#}-1, periods taken in
their order in the sample (gaps are ignored, as {cmd:reghdfe} does). {it:#} is the bandwidth (= lags + 1); the
default is floor(4(T/100)^(2/9)) + 1 with T the number of periods, and a bandwidth above T is reduced with
{cmd:reghdfe}'s warning. The time variable is the cluster variable of the degrees-of-freedom rules; the
small-sample factor is (N-1)/(N-df_m-df_a) T/(T-1), e(df_r) is at most T-1, and the header shows
{cmd:DK Bandwidth}. With instrumental variables, {opt vce(dkraay #)} means {cmd:ivreghdfe}'s {opt dkraay(#)}
(below; without {it:#}, the default above).

{phang}
{opt bw(#|auto)}, {opt kernel()}, {opt dkraay(#)}, {opt kiefer}, {opt psd0}, {opt psda} ({cmd:ivreghdfe} 1.1.4,
i.e. {cmd:ivreg2}, for OLS and IV). A kernel gives autocorrelation-consistent errors with lags on the time
variable in units of its period (calendar lags: a gap means a missing pair), within panels when the data are
{cmd:xtset}. The weight of lag {it:tau} is the kernel at {it:tau}/{it:bw}: Bartlett, Parzen, Tukey-Hanning and
Tukey-Hamming use lags below the bandwidth ({it:bw} = 1 means no lags, with {cmd:ivreg2}'s note), Truncated up to
it, and the spectral kernels (quadratic spectral, Danielle, Tent) all lags; {it:bw} need not be an integer.
With {opt vce(robust)} (or {cmd:pweight}s) the variance is HAC, without it AC (homoskedastic); with
{opt vce(cluster} {it:timevar}{cmd:)} it is Driscoll-Kraay ({opt dkraay(#)} is {cmd:bw(#)} with this cluster),
and with {opt vce(cluster} {it:panelvar timevar}{cmd:)} the two-way cluster-and-kernel variance of Thompson
(2011). {opt bw(auto)} selects the bandwidth by Newey and West (1994) for Bartlett, Parzen and quadratic
spectral kernels on time-series (not panel) data. {opt kiefer} is the truncated kernel with the bandwidth of the
whole time span, without {opt robust} (Kiefer 1980). {opt psd0} and {opt psda} make the covariance of the moment
conditions positive semidefinite (negative eigenvalues set to zero or to their absolute values).
The small-sample factors are {cmd:ivreghdfe}'s with the absorbed degrees of freedom as {cmd:sdofminus}:
N/(N-K-df_a) without a cluster, (N-1)/(N-K-df_a) G/(G-1) with one (G = periods, or the smaller of panels and
periods). Options, error messages, {cmd:e(vce)}, {cmd:e(kernel)}, {cmd:e(bw)}, {cmd:e(tvar)}, {cmd:e(ivar)},
{cmd:e(bwchoice)}, {cmd:e(hacsubtitleV)} and the header lines are those of {cmd:ivreghdfe}. {cmd:fweight}s are not
allowed, as in {cmd:ivreghdfe}. With OLS, {cmd:fixreg} posts {cmd:reghdfe}'s results and shows the
{cmd:ivreghdfe} description of the variance in the header ({it:fixreg extension} of {cmd:reghdfe}, which has no
kernel options; the numbers equal {cmd:ivreghdfe}'s without endogenous regressors).

{phang}
{opt vce(hc2)} and {opt vce(hc3)} (Stata's {cmd:regress}): the squared residual of observation j is divided by
1-h_jj (HC2) or (1-h_jj)^2 (HC3), with h_jj the leverage in the full design, i.e. including the fixed effects
and slopes, so the results equal {cmd:regress} {it:y x} {cmd:i.}{it:fe}{cmd:, vce(hc2)}; there is no N/(N-k)
factor, and {cmd:fweight}s count as repeated observations. {cmd:pweight}s are not allowed with {cmd:hc3}
({cmd:regress}'s rule). Observations with leverage 1 (e.g. kept singletons) contribute nothing. Not available
with instrumental variables (error 198, {cmd:ivreghdfe}'s message).

{phang}
{opt vce(crv3 clustervars)} ({it:fixreg extension}; the CRV3 of MacKinnon, Nielsen and Webb 2023, as defined
by {cmd:pyfixest}): the leave-one-cluster-out jackknife sum_g (b_(-g) - b)(b_(-g) - b)', centered at the
full-sample estimate, times the cluster small-sample factor of the model ({cmd:reghdfe}'s for OLS,
{cmd:ivreghdfe}'s for IV); several cluster variables combine by inclusion-exclusion with the multi-way
adjustment. The reported constant is jackknifed as the mean of the dependent variable minus the means of the
regressors times b_(-g) over the observations outside the cluster. IV allows at most two cluster variables.

{phang}
{opt vce(conley latvar lonvar} [{cmd:,} {opt cut:off(#)} {opt pix:el(#)} {opt dist:ance(triangular|spherical)}]{cmd:)}
({it:fixreg extension}; the Conley (1999) spatial variance of {cmd:fixest} 0.14.2): scores of observations
within {opt cutoff()} kilometers of each other (uniform kernel) are correlated; latitude and longitude are in
degrees. Without {opt cutoff()} the cutoff is {cmd:fixest}'s data-driven choice (stored in
{cmd:e(conley_cutoff)}). {opt pixel(#)} (km, default 0) first sums the scores within grid cells of that size;
{opt distance()} is {cmd:fixest}'s planar approximation ({cmd:triangular}, default) or the great-circle distance
({cmd:spherical}). The small-sample factor is N/(N-df_m-df_a), and e(df_r) = N-df_m-df_a.

{phang}
{opt vce(bootstrap} [{it:clustvar}] [{cmd:,} {opt r:eps(#)} {opt seed(#)} {opt cl:uster(var)} {opt st:rata(varlist)} {opt l:evel(#)}]{cmd:)}
(also {opt bs}, {opt boot}): native nonparametric pairs or one-way cluster bootstrap (clustered when
{it:clustvar} or {opt cluster()} is given, optionally stratified by {opt strata()}). Uses thread-independent
replications, empirical VCE with (B_ok - 1) denominator (no small-sample adjustment), normal z inference, and
stores {cmd:e(b_bs)}, {cmd:e(bias)}, {cmd:e(se)}, {cmd:e(z0)}, {cmd:e(reps)}, {cmd:e(ci_normal)},
{cmd:e(ci_percentile)} and {cmd:e(ci_bc)} for {cmd:estat bootstrap}. Cannot be combined with {opt wildboot()},
HAC/kernel options, multi-way clustering, or unclustered {cmd:fweight}s (which are allowed when
clustered). With fine fixed effects (small group size), pairs bootstrap can inflate variance; prefer clustering at the fixed-effect level.


{marker ignored}{...}
{title:Accepted but ignored, and unsupported options}

{pstd}
Solver-tuning options of {cmd:reghdfe} are accepted and ignored with a note, because {cmd:fixreg} uses its own
solver: {opt technique()}, {opt transform()}, {opt acceleration()}, {opt preconditioner()}, {opt poolsize()} and
{opt compact}.

{pstd}
The following {cmd:reghdfe} features are not supported and stop with error 198:
{opt individual()}, {opt group()} and {opt aggregation()} (group fixed effects). Of the {cmd:ivreghdfe}
estimators only 2SLS is available, and of its variance options {opt sw}, {opt center}, {opt dofminus()} and
{opt sdofminus()} are not supported. The clustered forms {cmd:vce(hc2} {it:clustvar}{cmd:)} and
{cmd:vce(hc3} {it:clustvar}{cmd:)} of Stata's {cmd:regress} (Bell-McCaffrey) are not supported.


{marker differences}{...}
{title:Differences from reghdfe}

{phang2}o Saved fixed effects ({it:target}{cmd:=} and {cmd:savefe}) are normalized: every intercept fixed effect
other than the first (the one with the most categories) has a weighted mean of zero, and the first absorbs the
shift. Only their sum per observation (the {cmd:d} prediction) is unique; how the sum splits across fixed effects
depends on the algorithm and differs from {cmd:reghdfe}'s split.{p_end}
{phang2}o {cmd:e(ic)} reports the iterations of {cmd:fixreg}'s solver, which differ from {cmd:reghdfe}'s.
Estimation messages read "(fixreg converged in # iterations)".{p_end}
{phang2}o String variables are allowed inside fixed-effect and cluster interactions ({cmd:reghdfe} rejects them).{p_end}
{phang2}o {cmd:e(estat_cmd)} is {cmd:fixreg_estat} (OLS, and IV with {cmd:vce(bootstrap)}), which provides
{cmd:estat bootstrap} as well as the subcommands of {cmd:reghdfe_estat} ({cmd:estat summarize}, {cmd:estat vce},
{cmd:estat ic}); unlike {cmd:reghdfe_estat}, {cmd:estat summarize} passes its variable list and options on to
{help estat summarize}. After non-bootstrap IV estimation it is not set, as after {cmd:ivreghdfe}.{p_end}
{phang2}o When the model fits the data exactly (residual sum of squares at most 1e-20 times the total sum of
squares), {cmd:fixreg} prints a note after the table that the standard errors are not meaningful
({cmd:reghdfe} prints nothing). The stored results are not affected.{p_end}
{phang2}o The mobility-group identifiers saved by {opt groupvar()} describe the same groups as {cmd:reghdfe}'s but
may be numbered differently.{p_end}
{phang2}o Notes that the plugin prints (e.g. the multi-way clustering adjustment) may appear before the
collinearity notes rather than after them.{p_end}
{phang2}o After the Cameron-Gelbach-Miller adjustment of multi-way clustered standard errors, {cmd:reghdfe}
sometimes posts a zero {cmd:e(V)} (standard errors shown as "."), with the warning "variance matrix is
nonsymmetric or highly singular", because the two triangles of its adjusted matrix differ in the last digit;
{cmd:fixreg} posts the adjusted matrix.{p_end}
{phang2}o Extensions of the variance options (see {help fixreg##variance:Variance estimators}): the
{cmd:ivreghdfe} kernel options, {cmd:vce(hc2)}, {cmd:vce(hc3)}, {cmd:vce(crv3)} and {cmd:vce(conley)}.
{cmd:ivreghdfe}'s combination errors are raised before estimation (after the singleton message in
{cmd:ivreghdfe}), and an error code of 9 is kept where {cmd:reghdfe} uses it ({cmd:vce(dkraay)}).{p_end}


{marker postestimation}{...}
{title:Postestimation}

{p 8 16 2}{cmd:predict} {newvar} {ifin} [{cmd:,} {it:statistic}]{p_end}

{synoptset 16}{...}
{synopthdr:statistic}
{synoptline}
{synopt :{opt xb}}fitted values without the fixed effects; the default{p_end}
{synopt :{opt stdp}}standard error of the prediction (of the xb component){p_end}
{synopt :{opt r:esiduals}}residuals (requires {opt residuals()}){p_end}
{synopt :{opt d}}sum of the fixed effects, {it:y} - xb - residual (requires {opt residuals()}){p_end}
{synopt :{opt xbd}}xb + d = {it:y} - residual (requires {opt residuals()}){p_end}
{synopt :{opt dr:esiduals}}{it:y} - xb (requires {opt residuals()}){p_end}
{synopt :{opt sc:ore}}same as {opt residuals}{p_end}
{synoptline}

{pstd}
{help test}, {help lincom}, {help nlcom}, {help estimates} and {help margins} work as after {cmd:regress}
({cmd:margins} uses the xb component; {cmd:residuals} and {cmd:score} are not allowed in {cmd:margins}).
{cmd:estat summarize}, {cmd:estat vce} and {cmd:estat ic} work as after {cmd:reghdfe} ({cmd:estat ic} counts
e(df_m) + 1 parameters). Typing {cmd:fixreg} without arguments replays the results.


{marker examples}{...}
{title:Examples}

{phang2}{cmd:. webuse nlswork, clear}{p_end}
{phang2}{cmd:. fixreg ln_wage age ttl_exp tenure, absorb(idcode year occ_code) vce(cluster idcode)}{p_end}
{phang2}{cmd:. fixreg ln_wage age i.race c.age#c.age, absorb(idcode year) vce(cluster idcode year)}{p_end}
{phang2}{cmd:. fixreg ln_wage tenure, absorb(fe1=idcode fe2=year##c.age) residuals(res)}{p_end}
{phang2}{cmd:. predict double dhat, d}{p_end}
{phang2}{cmd:. fixreg ln_wage tenure [aw=hours], absorb(idcode ind_code#year) threads(8)}{p_end}
{phang2}{cmd:. xtset idcode year}{p_end}
{phang2}{cmd:. fixreg ln_wage age ttl_exp tenure, absorb(idcode) vce(dkraay 3)}{p_end}
{phang2}{cmd:. fixreg ln_wage age (tenure = union south), absorb(idcode) vce(robust) bw(3) kernel(parzen)}{p_end}
{phang2}{cmd:. fixreg ln_wage age ttl_exp tenure, absorb(idcode year) vce(hc3)}{p_end}
{phang2}{cmd:. fixreg ln_wage age ttl_exp tenure, absorb(idcode year) vce(crv3 ind_code)}{p_end}
{phang2}{cmd:. fixreg ln_wage age ttl_exp tenure, absorb(idcode year) vce(cluster idcode) wildboot(tenure = 0, reps(999) seed(42))}{p_end}
{phang2}{cmd:. fixreg ln_wage age ttl_exp tenure, absorb(idcode year) vce(bootstrap idcode, reps(99) seed(42))}{p_end}
{phang2}{cmd:. estat bootstrap, all}{p_end}


{marker results}{...}
{title:Stored results}

{pstd}
{cmd:fixreg} stores the following in {cmd:e()}:

{synoptset 24 tabbed}{...}
{p2col 5 24 28 2: Scalars}{p_end}
{synopt:{cmd:e(N)}}number of observations{p_end}
{synopt:{cmd:e(N_full)}}number of observations before dropping singletons{p_end}
{synopt:{cmd:e(num_singletons)}}number of singleton observations dropped{p_end}
{synopt:{cmd:e(drop_singletons)}}1 if singletons were dropped{p_end}
{synopt:{cmd:e(N_hdfe)}}number of absorbed terms ({cmd:1} without {opt absorb()}){p_end}
{synopt:{cmd:e(N_hdfe_extended)}}number of absorbed coefficient slots (intercepts and slopes){p_end}
{synopt:{cmd:e(df_a)}}degrees of freedom absorbed by the fixed effects{p_end}
{synopt:{cmd:e(df_a_initial)}}number of fixed-effect categories{p_end}
{synopt:{cmd:e(df_a_redundant)}}number of redundant fixed-effect parameters{p_end}
{synopt:{cmd:e(df_a_nested)}}number of fixed-effect parameters nested within clusters{p_end}
{synopt:{cmd:e(rank)}}rank of e(V) excluding the constant{p_end}
{synopt:{cmd:e(df_m)}}model degrees of freedom{p_end}
{synopt:{cmd:e(df_r)}}residual degrees of freedom{p_end}
{synopt:{cmd:e(tss)}}total sum of squares{p_end}
{synopt:{cmd:e(tss_within)}}sum of squares of the partialled-out dependent variable{p_end}
{synopt:{cmd:e(rss)}}residual sum of squares{p_end}
{synopt:{cmd:e(mss)}}model sum of squares (tss - rss){p_end}
{synopt:{cmd:e(r2)}}R-squared{p_end}
{synopt:{cmd:e(r2_a)}}adjusted R-squared{p_end}
{synopt:{cmd:e(r2_within)}}within R-squared{p_end}
{synopt:{cmd:e(r2_a_within)}}adjusted within R-squared{p_end}
{synopt:{cmd:e(rmse)}}root mean squared error{p_end}
{synopt:{cmd:e(F)}}F statistic{p_end}
{synopt:{cmd:e(ll)}}log likelihood{p_end}
{synopt:{cmd:e(ll_0)}}log likelihood of the fixed-effects-only model{p_end}
{synopt:{cmd:e(sumweights)}}sum of the weights{p_end}
{synopt:{cmd:e(ic)}}number of solver iterations{p_end}
{synopt:{cmd:e(converged)}}1 if the solver converged{p_end}
{synopt:{cmd:e(report_constant)}}1 if the constant is reported{p_end}
{synopt:{cmd:e(N_clust)}}number of clusters (minimum across cluster variables){p_end}
{synopt:{cmd:e(N_clust#)}}number of clusters of the #th cluster variable{p_end}
{synopt:{cmd:e(N_clustervars)}}number of cluster variables{p_end}
{synopt:{cmd:e(dkraay_bw)}}Driscoll-Kraay bandwidth (lags + 1) used by {cmd:vce(dkraay)}{p_end}
{synopt:{cmd:e(bw)}}kernel bandwidth used (also the result of {cmd:bw(auto)} and of {cmd:kiefer}){p_end}
{synopt:{cmd:e(conley_cutoff)}}Conley cutoff (km) used{p_end}
{synopt:{cmd:e(conley_pixel)}}Conley pixel size (km){p_end}
{synopt:{cmd:e(wb_stat)}, {cmd:e(wb_p)}}wild bootstrap test statistic and p-value{p_end}
{synopt:{cmd:e(wb_reps)}, {cmd:e(wb_reps_feasible)}, {cmd:e(wb_q)}}bootstrap replications, feasible count, and restrictions count{p_end}
{synopt:{cmd:e(wb_full_enum)}, {cmd:e(wb_impose_null)}, {cmd:e(wb_ssc)}, {cmd:e(wb_level)}}full-enumeration flag, null-imposed flag, small-sample factor, and CI level{p_end}
{synopt:{cmd:e(wb_n_clust)}, {cmd:e(wb_point)}, {cmd:e(wb_se)}, {cmd:e(wb_ci_lo)}, {cmd:e(wb_ci_hi)}}bootstrap clusters, point estimate, bootstrap SE, and CI endpoints ({cmd:q = 1}){p_end}
{synopt:{cmd:e(N_reps)}, {cmd:e(N_misreps)}, {cmd:e(bs_seed)}, {cmd:e(level)}, {cmd:e(N_strata)}, {cmd:e(bs_version)}}nonparametric bootstrap counts, seed, level, strata, and version ({cmd:vce(bootstrap)}){p_end}
{synopt:{cmd:e(chi2)}, {cmd:e(p)}, {cmd:e(chi2df)}}Wald chi-squared test, p-value, and degrees of freedom ({cmd:vce(bootstrap)}){p_end}

{synoptset 24 tabbed}{...}
{p2col 5 24 28 2: Macros}{p_end}
{synopt:{cmd:e(cmd)}}{cmd:fixreg}{p_end}
{synopt:{cmd:e(cmdline)}}command as typed{p_end}
{synopt:{cmd:e(model)}}{cmd:ols}{p_end}
{synopt:{cmd:e(depvar)}}name of the dependent variable{p_end}
{synopt:{cmd:e(indepvars)}}names of the regressors sent to the solver, plus {cmd:_cons}{p_end}
{synopt:{cmd:e(absvars)}}absorbed terms as typed{p_end}
{synopt:{cmd:e(extended_absvars)}}absorbed coefficient slots{p_end}
{synopt:{cmd:e(dofmethod)}}degrees-of-freedom adjustments used{p_end}
{synopt:{cmd:e(title)}}{cmd:HDFE Linear regression}{p_end}
{synopt:{cmd:e(title2)}}{cmd:Absorbing # HDFE group(s)}{p_end}
{synopt:{cmd:e(title3)}}{cmd:Statistics robust to heteroskedasticity} (clustered errors, {cmd:dkraay}, {cmd:conley}); with a kernel, {cmd:e(hacsubtitleV)}{p_end}
{synopt:{cmd:e(title4)}}{cmd:and autocorrelation (Driscoll-Kraay)} ({cmd:dkraay}), {cmd:and spatial correlation (Conley)} ({cmd:conley}); with a kernel, {cmd:e(hacsubtitleV2)}{p_end}
{synopt:{cmd:e(vce)}}{cmd:ols}, {cmd:robust}, {cmd:cluster}, {cmd:dkraay}, {cmd:hc2}, {cmd:hc3}, {cmd:crv3}, {cmd:conley} or {cmd:bootstrap}; with a kernel, {cmd:ivreghdfe}'s description (e.g. {cmd:robust hac bartlett bw=3}){p_end}
{synopt:{cmd:e(vcetype)}}{cmd:Robust} for robust, clustered, Driscoll-Kraay and HAC errors; {cmd:Robust HC2}, {cmd:Robust HC3} ({cmd:regress}); {cmd:CRV3}; {cmd:Conley}; {cmd:Bootstrap}{p_end}
{synopt:{cmd:e(prefix)}}{cmd:bootstrap} ({cmd:vce(bootstrap)}){p_end}
{synopt:{cmd:e(seed)}, {cmd:e(strata)}, {cmd:e(chi2type)}}bootstrap seed string, strata variable, and {cmd:Wald} ({cmd:vce(bootstrap)}){p_end}
{synopt:{cmd:e(kernel)}}kernel ({cmd:Bartlett}, {cmd:Parzen}, {cmd:Truncated}, {cmd:Tukey-Hanning}, {cmd:Tukey-Hamming}, {cmd:Quadratic Spectral}, {cmd:Danielle}, {cmd:Tent}){p_end}
{synopt:{cmd:e(tvar)}, {cmd:e(ivar)}}time and panel variables of the kernel{p_end}
{synopt:{cmd:e(bwchoice)}}bandwidth selection of {cmd:bw(auto)}{p_end}
{synopt:{cmd:e(hacsubtitleV)}, {cmd:e(hacsubtitleV2)}}{cmd:ivreghdfe}'s description of the kernel variance{p_end}
{synopt:{cmd:e(conley_lat)}, {cmd:e(conley_lon)}, {cmd:e(conley_distance)}}Conley coordinates and distance{p_end}
{synopt:{cmd:e(clustvar)}}cluster variables{p_end}
{synopt:{cmd:e(clustvar#)}}#th cluster variable{p_end}
{synopt:{cmd:e(wtype)}}weight type{p_end}
{synopt:{cmd:e(wexp)}}weight expression{p_end}
{synopt:{cmd:e(resid)}}name of the residuals variable{p_end}
{synopt:{cmd:e(predict)}}{cmd:fixreg_p}{p_end}
{synopt:{cmd:e(estat_cmd)}}{cmd:fixreg_estat} (OLS){p_end}
{synopt:{cmd:e(footnote)}}{cmd:_rf_footnote}{p_end}
{synopt:{cmd:e(marginsnotok)}}predictions not allowed by {cmd:margins}{p_end}
{synopt:{cmd:e(properties)}}{cmd:b V}{p_end}
{synopt:{cmd:e(wb_method)}, {cmd:e(wb_boottype)}, {cmd:e(wb_weights)}, {cmd:e(wb_pvaltype)}, {cmd:e(wb_stattype)}, {cmd:e(wb_bootcluster)}}wild bootstrap method, type, weights, p-value type, statistic type, and bootcluster{p_end}

{synoptset 24 tabbed}{...}
{p2col 5 24 28 2: Matrices}{p_end}
{synopt:{cmd:e(b)}}coefficient vector{p_end}
{synopt:{cmd:e(V)}}variance-covariance matrix of the estimators{p_end}
{synopt:{cmd:e(dof_table)}}absorbed degrees of freedom: categories, redundant, coefficients, inexact, nested{p_end}
{synopt:{cmd:e(wb_ci)}}1 x 2 wild bootstrap confidence interval ({cmd:q = 1}){p_end}
{synopt:{cmd:e(b_bs)}, {cmd:e(bias)}, {cmd:e(se)}, {cmd:e(z0)}, {cmd:e(reps)}}bootstrap means, bias, SEs, bias-correction z0, and completed replications ({cmd:vce(bootstrap)}){p_end}
{synopt:{cmd:e(ci_normal)}, {cmd:e(ci_percentile)}, {cmd:e(ci_bc)}}2 x K bootstrap normal, percentile, and BC confidence intervals ({cmd:vce(bootstrap)}){p_end}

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
{cmd:fixreg} reproduces the conventions of {cmd:reghdfe} by Sergio Correia; its header and footnote displays are
adapted from {cmd:reghdfe} (MIT license). Please cite reghdfe when reporting results:{p_end}

{phang}Correia, S. 2016. Linear Models with High-Dimensional Fixed Effects: An Efficient and Feasible Estimator.
Working paper.{p_end}
