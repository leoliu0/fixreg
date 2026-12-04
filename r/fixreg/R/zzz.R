# Registers methods on generics of suggested packages when (and if) they are loaded:
# generics::tidy / glance (broom, modelsummary) and the fixest accessors, so that fixreg results
# also work with those functions when fixest is attached after fixreg. fixest's fixef() is
# nlme's generic (re-exported).
s3_register <- function(pkg, generic, class, fun) {
  register <- function(...) {
    ns <- asNamespace(pkg)
    if (exists(generic, envir = ns, inherits = FALSE)) registerS3method(generic, class, fun, envir = ns)
  }
  if (isNamespaceLoaded(pkg)) register()
  setHook(packageEvent(pkg, "onLoad"), register)
}

.onLoad <- function(libname, pkgname) {
  s3_register("generics", "tidy", "fixreg", tidy.fixreg)
  s3_register("generics", "glance", "fixreg", glance.fixreg)
  s3_register("fixest", "se", "fixreg", se.fixreg)
  s3_register("fixest", "tstat", "fixreg", tstat.fixreg)
  s3_register("fixest", "pvalue", "fixreg", pvalue.fixreg)
  s3_register("fixest", "coeftable", "fixreg", coeftable.fixreg)
  s3_register("nlme", "fixef", "fixreg", fixef.fixreg)
  invisible(NULL)
}
