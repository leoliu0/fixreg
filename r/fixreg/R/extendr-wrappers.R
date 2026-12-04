# Calls into the Rust library (src/rust/src/lib.rs, extendr module `fixreg`). Rust errors come
# back as `extendr_error` conditions (extendr feature `result_condition`) and are raised here.

rust_result <- function(x) {
  if (inherits(x, "extendr_error")) stop(x$value, call. = FALSE)
  x
}

fixreg_fit <- function(input, spec, nthreads) {
  rust_result(.Call(wrap__fixreg_fit, input, spec, as.integer(nthreads)))
}

fixreg_vcov <- function(state, kind, ssc, factors, factor_names, cluster, vars, nthreads) {
  rust_result(.Call(wrap__fixreg_vcov, state, kind, ssc, factors, factor_names, cluster, vars, as.integer(nthreads)))
}

fixreg_core_version <- function() .Call(wrap__fixreg_core_version)

fixreg_fixef <- function(state, nthreads, min_norm = FALSE) {
  rust_result(.Call(wrap__fixreg_fixef, state, as.integer(nthreads), isTRUE(min_norm)))
}

fixreg_fixef_references <- function(state, order, nthreads) {
  rust_result(.Call(wrap__fixreg_fixef_references, state, as.integer(order), as.integer(nthreads)))
}

fixreg_bias_dims <- function(input, spec, bias, nthreads) {
  rust_result(.Call(wrap__fixreg_bias_dims, input, spec, bias, as.integer(nthreads)))
}

fixreg_bias_corr <- function(input, spec, bias, nthreads) {
  rust_result(.Call(wrap__fixreg_bias_corr, input, spec, bias, as.integer(nthreads)))
}

fixreg_apes <- function(input, spec, at, ape, nthreads) {
  rust_result(.Call(wrap__fixreg_apes, input, spec, at, ape, as.integer(nthreads)))
}

fixreg_wildboot <- function(input, spec, wb, nthreads) {
  rust_result(.Call(wrap__fixreg_wildboot, input, spec, wb, as.integer(nthreads)))
}

fixreg_bootstrap_ci <- function(b_hat, draws, level) {
  rust_result(.Call(wrap__fixreg_bootstrap_ci, b_hat, draws, as.double(level)))
}
