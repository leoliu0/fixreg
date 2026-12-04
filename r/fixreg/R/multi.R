# Multiple estimations (several dependent variables, stepwise functions, split samples).

new_multi <- function(results, ids) {
  names(results) <- vapply(ids, function(id) paste0(names(id), ": ", id, collapse = "; "), "")
  structure(results, class = "fixreg_multi", ids = ids)
}

#' Multiple estimations
#'
#' A `fixreg_multi` object is a list of `fixreg` objects (one per estimation, fixest order:
#' sample, fixed effects, dependent variable, right-hand side). Methods apply to every
#' estimation.
#'
#' @param x,object A `fixreg_multi` object.
#' @param i Indices or names of estimations.
#' @param ... Passed to the methods of each estimation.
#' @return `print()`: `x`, invisibly. `[` and `summary()`: a `fixreg_multi` object. `as.list()`:
#'   a list of `fixreg` objects. `coef()`: data frame with one row per estimation and one column
#'   per coefficient. `nobs()`: number of observations of each estimation.
#' @examples
#' data(trade_toy, package = "fixreg")
#' ms <- feols(y ~ csw(x1, x2) | id + year, trade_toy, nthreads = 2)
#' ms
#' coef(ms)
#' nobs(ms)
#' summary(ms[2], vcov = ~id)
#' @name fixreg_multi
NULL

#' @rdname fixreg_multi
#' @export
print.fixreg_multi <- function(x, ...) {
  print(etable(x, ...))
  invisible(x)
}

#' @rdname fixreg_multi
#' @export
`[.fixreg_multi` <- function(x, i) {
  ids <- attr(x, "ids")
  names(ids) <- names(x)
  sel <- unclass(x)[i]
  structure(sel, class = "fixreg_multi", ids = unname(ids[names(sel)]))
}

#' @rdname fixreg_multi
#' @export
as.list.fixreg_multi <- function(x, ...) {
  out <- unclass(x)
  attr(out, "ids") <- NULL
  out
}

#' @rdname fixreg_multi
#' @export
summary.fixreg_multi <- function(object, ...) {
  out <- lapply(object, summary.fixreg, ...)
  structure(out, class = "fixreg_multi", ids = attr(object, "ids"))
}

# One row per estimation, one column per coefficient (fixest layout).
multi_table <- function(object, f) {
  vals <- lapply(object, f)
  coef_names <- unique(unlist(lapply(vals, names)))
  ids <- attr(object, "ids")
  id_cols <- unique(unlist(lapply(ids, names)))
  rows <- lapply(seq_along(vals), function(k) {
    idv <- stats::setNames(as.list(ids[[k]][id_cols]), id_cols)
    v <- stats::setNames(as.list(unname(vals[[k]][coef_names])), coef_names)
    c(list(id = k), idv, v)
  })
  out <- do.call(rbind, lapply(rows, function(r) as.data.frame(r, check.names = FALSE, stringsAsFactors = FALSE)))
  out
}

#' @rdname fixreg_multi
#' @export
coef.fixreg_multi <- function(object, ...) multi_table(object, coef.fixreg)

#' @export
se.fixreg_multi <- function(object, ...) multi_table(object, function(m) se.fixreg(m, ...))

#' @export
tstat.fixreg_multi <- function(object, ...) multi_table(object, function(m) tstat.fixreg(m, ...))

#' @export
pvalue.fixreg_multi <- function(object, ...) multi_table(object, function(m) pvalue.fixreg(m, ...))

#' @export
coeftable.fixreg_multi <- function(object, ...) lapply(object, coeftable.fixreg, ...)

#' @rdname fixreg_multi
#' @export
nobs.fixreg_multi <- function(object, ...) vapply(object, nobs.fixreg, 0L)
