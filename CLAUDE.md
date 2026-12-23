# fixreg rules

## Correctness comes first

**Correct estimates are the most important thing in this project.** They outrank speed, features,
compatibility and release dates. fixreg must never return a wrong estimate without saying so.

1. **Never trade correctness for speed.** A change that can alter a coefficient, a standard error or
   the estimation sample beyond solver tolerance is a bug, however much faster it is.
2. **Never drop an observation without proof.** Only singletons, all-zero fixed-effect groups and
   observations with a verified certificate of separation leave the sample. A tolerance, a heuristic
   or a time limit is not proof. (Exception: `separation(mu)` without `relu`, a rule of thumb the user
   asks for by name.)
3. **When in doubt, fail loudly.** If a result cannot be verified, stop with an error or report it as
   incomplete. Do not return a plausible number. Convergence of a solver is not verification:
   check the answer itself, as `fixppml` does with the first-order conditions of every fit
   (`crates/fixreg-core/src/glm/check.rs`). The accuracy that a warning states must be true.
4. **Every path counts.** Weights, absorbed slopes, many regressors, many levels, fallback solvers and
   non-default options must meet the same standard as the default. Test the fallbacks, not only the
   fast path.
5. **Check against independent references**, not against an earlier fixreg version or another path of
   the same code: exact answers (linear programming, fits in 60-digit arithmetic), `ppmlhdfe` /
   `reghdfe` / `ivreghdfe`, and `feppml` / `fereg`. Where they disagree, find out which one is right,
   and prove it. A reference can be wrong too.
6. **Fresh data before every release.** Run the exact-answer models with new random seeds
   (`gen_sep_random.py`, `gen_sep_more.py`, `gen_sep_uneven.py` and `exact_fits.py` in
   `crates/fixreg-core/tests/data`), the Stata suites and the real-data suite. A suite that has
   always passed says little about cases it does not contain.
7. **A wrong estimate blocks the release** until it is fixed and has a test that fails on the old code.
8. **Report honestly.** State what was tested, what was not, and every known wrong result, including
   those in versions already released.
