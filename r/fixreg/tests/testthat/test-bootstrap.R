# Nonparametric pairs, cluster, and stratified bootstrap across OLS, IV, Poisson, and logit.

make_bs_data <- function(n = 240, seed = 20261124) {
  set.seed(seed)
  st <- rep(1:3, length.out = n)
  cl_in_s <- rep(rep(1:10, each = 8), length.out = n)
  cl <- (st - 1L) * 10L + cl_in_s
  cl_shared <- rep(1:10, length.out = n)
  fe1 <- rep(1:12, each = 20)[seq_len(n)]
  fe2 <- rep(1:6, length.out = n)
  fe3 <- sample.int(4L, n, TRUE)
  x1 <- rnorm(n) + 0.25 * st
  x2 <- rnorm(n) - 0.15 * fe2
  z1 <- rnorm(n)
  z2 <- rnorm(n)
  u <- rnorm(n)
  endo <- 0.6 * z1 + 0.4 * z2 + 0.4 * u + 0.2 * (fe1 %% 4) + rnorm(n, sd = 0.5)
  a <- rnorm(12)[fe1]
  b <- rnorm(6)[fe2]
  e <- rnorm(n, sd = 0.6) + 0.25 * rnorm(30)[cl]
  y <- 1.2 + 0.7 * x1 - 0.5 * x2 + a + b + e
  y_iv <- 0.8 + 0.9 * endo + 0.5 * x1 + a + b + u + e
  yp <- rpois(n, exp(0.3 + 0.35 * x1 - 0.25 * x2 + 0.2 * a + 0.15 * b))
  yb <- rbinom(n, 1L, stats::plogis(0.5 * x1 - 0.4 * x2 + 0.3 * a + 0.2 * b))
  data.frame(
    st = st, st2 = ifelse(fe2 %% 2 == 0, "E", "O"),
    cl = cl, cl_shared = cl_shared, fe1 = fe1, fe2 = fe2, fe3 = fe3,
    x1 = x1, x2 = x2, z1 = z1, z2 = z2, endo = endo,
    y = y, y_iv = y_iv, yp = yp, yb = yb,
    stringsAsFactors = FALSE
  )
}

bs_d <- make_bs_data()

test_that("pairs, cluster, and stratified bootstrap work across OLS, IV, Poisson, and logit", {
  m_pairs <- feols(y ~ x1 + x2 | fe1, bs_d, vcov = "bootstrap")
  expect_identical(m_pairs$vcov_info$label, "Bootstrap (R=50)")
  expect_false(isTRUE(m_pairs$vcov_info$t_dist))
  expect_true(is.na(m_pairs$vcov_info$df_t))
  expect_identical(colnames(m_pairs$coeftable)[3:4], c("z value", "Pr(>|z|)"))
  expect_equal(unname(m_pairs$se), unname(m_pairs$bootstrap$se), tolerance = 1e-12)
  expect_equal(unname(diag(vcov(m_pairs))), unname(m_pairs$bootstrap$se^2), tolerance = 1e-12)
  expect_identical(dim(m_pairs$bootstrap$draws), c(50L, 2L))
  expect_identical(colnames(m_pairs$bootstrap$draws), names(coef(m_pairs)))

  # Intercept ordering checks coef_perm alignment (intercept, endog, x).
  m_no_fe <- feols(y ~ x1 + x2, bs_d, vcov = bootstrap(reps = 25, seed = 7) ~ cl)
  expect_identical(names(coef(m_no_fe)), c("(Intercept)", "x1", "x2"))
  expect_identical(colnames(m_no_fe$bootstrap$draws), names(coef(m_no_fe)))
  expect_identical(rownames(m_no_fe$bootstrap$ci_bc), names(coef(m_no_fe)))
  expect_equal(unname(colMeans(m_no_fe$bootstrap$draws)), unname(m_no_fe$bootstrap$b_mean), tolerance = 1e-12)
  expect_equal(unname(m_no_fe$bootstrap$b_mean - coef(m_no_fe)), unname(m_no_fe$bootstrap$bias), tolerance = 1e-12)
  expect_equal(plain(cov(m_no_fe$bootstrap$draws)), plain(vcov(m_no_fe)), tolerance = 1e-12)

  # IV + first stage permutation alignment.
  m_iv <- feols(y_iv ~ x1 | fe1 | endo ~ z1 + z2, bs_d, vcov = bootstrap(reps = 24, seed = 11) ~ cl)
  expect_identical(names(coef(m_iv)), c("fit_endo", "x1"))
  expect_identical(colnames(m_iv$bootstrap$draws), c("fit_endo", "x1"))
  expect_equal(plain(cov(m_iv$bootstrap$draws)), plain(vcov(m_iv)), tolerance = 1e-12)
  fs <- summary(m_iv, stage = 1)
  expect_false(is.null(fs$bootstrap))
  expect_identical(colnames(fs$bootstrap$draws), names(coef(fs)))
  expect_equal(plain(cov(fs$bootstrap$draws)), plain(vcov(fs)), tolerance = 1e-12)

  # Poisson & Logit.
  m_p <- fepois(yp ~ x1 + x2 | fe1, bs_d, vcov = bootstrap(reps = 24, seed = 19) ~ cl)
  expect_equal(plain(cov(m_p$bootstrap$draws)), plain(vcov(m_p)), tolerance = 1e-12)
  m_l <- feglm(yb ~ x1 + x2 | fe2, bs_d, family = "logit", vcov = bootstrap(reps = 24, seed = 23) ~ cl)
  expect_equal(plain(cov(m_l$bootstrap$draws)), plain(vcov(m_l)), tolerance = 1e-12)
})

test_that("formula, request, vcov_bootstrap(), strata, and seed=0 interfaces work and stay deterministic", {
  m1 <- feols(y ~ x1 + x2 | fe1, bs_d, vcov = bootstrap(reps = 30, seed = 42, level = 0.90) ~ cl, nthreads = 1)
  m2 <- feols(y ~ x1 + x2 | fe1, bs_d, vcov = bootstrap(reps = 30, seed = 42, level = 0.90) ~ cl, nthreads = 2)
  expect_identical(m1$vcov_info$label, "Bootstrap (cl, R=30)")
  expect_equal(vcov(m1), vcov(m2), tolerance = 1e-14)
  expect_equal(m1$bootstrap$draws, m2$bootstrap$draws, tolerance = 1e-14)
  expect_identical(attr(vcov(m1, attr = TRUE), "G"), c(cl = 30))

  # Stratified pairs + stratified clustered + interaction cl and strata; seed = 0 preserved.
  m_st_p <- feols(y ~ x1 + x2 | fe2, bs_d, vcov = bootstrap(reps = 20, seed = 0, strata = "st"))
  expect_identical(m_st_p$vcov_info$label, "Bootstrap (strata=st, R=20)")
  expect_equal(m_st_p$bootstrap$seed, 0)
  expect_equal(m_st_p$bootstrap$n_strata, 3L)
  expect_null(m_st_p$bootstrap$n_clusters)

  expect_warning(
    m_st_c <- feols(y ~ x1 + x2 | fe2, bs_d, vcov = bootstrap(reps = 20, seed = 42, strata = ~st) ~ cl_shared),
    "stratum-local resampling units",
    fixed = TRUE
  )
  expect_identical(m_st_c$vcov_info$label, "Bootstrap (cl_shared, strata=st, R=20)")
  expect_equal(m_st_c$bootstrap$n_strata, 3L)
  expect_gt(m_st_c$bootstrap$n_clusters, 10L) # U = sum_s G_s > 10 because cl_shared spans strata
  expect_equal(m_st_c$vcov_info$n_clusters, c(cl_shared = m_st_c$bootstrap$n_clusters))

  # Interacted cluster and interacted strata (~s1^s2, cl^fe2).
  expect_warning(
    m_int <- feols(y ~ x1 + x2, bs_d, vcov = bootstrap(reps = 15, seed = 9, strata = ~st^st2) ~ cl_shared^fe3),
    "stratum-local resampling units",
    fixed = TRUE
  )
  expect_identical(m_int$vcov_info$label, "Bootstrap (cl_shared^fe3, strata=st^st2, R=15)")
  expect_equal(m_int$bootstrap$n_strata, 6L)

  # M3: post-hoc ssc update on a random-seed bootstrap fit preserves seed & VCOV
  m_rand <- feols(y ~ x1 + x2, bs_d, vcov = "bootstrap")
  s_ssc <- summary(m_rand, ssc = ssc(K.adj = FALSE))
  expect_equal(s_ssc$bootstrap$seed, m_rand$bootstrap$seed)
  expect_equal(vcov(s_ssc), vcov(m_rand), tolerance = 1e-14)

  # vcov_bootstrap() as request object and post-hoc matrix extractor.
  m_base <- feols(y ~ x1 + x2 | fe1, bs_d)
  m_req <- feols(y ~ x1 + x2 | fe1, bs_d, vcov = vcov_bootstrap(cluster = ~cl, reps = 30, seed = 42, level = 0.90))
  expect_equal(vcov(m_req), vcov(m1), tolerance = 1e-14)
  V_post <- vcov_bootstrap(m_base, ~cl, reps = 30, seed = 42, level = 0.90)
  expect_equal(plain(V_post), plain(vcov(m1)), tolerance = 1e-14)
  expect_identical(attr(V_post, "type"), "Bootstrap (cl, R=30)")

  # Unique partial abbreviation "b" works, and NULL seed respects R's set.seed().
  set.seed(123)
  a1 <- feols(y ~ x1 + x2, bs_d, vcov = "b")
  set.seed(123)
  a2 <- feols(y ~ x1 + x2, bs_d, vcov = "bootstrap")
  expect_equal(a1$bootstrap$seed, a2$bootstrap$seed)
  expect_equal(a1$bootstrap$draws, a2$bootstrap$draws, tolerance = 1e-14)
})

test_that("post-hoc summary, confint(type=...), bootstrap_summary, tidy, etable, and print work", {
  base <- feols(y ~ x1 + x2 | fe1, bs_d)
  req <- bootstrap(reps = 30, seed = 42, level = 0.90) ~ cl
  direct <- feols(y ~ x1 + x2 | fe1, bs_d, vcov = req)
  post <- summary(base, vcov = req)
  expect_equal(vcov(post), vcov(direct), tolerance = 1e-14)
  expect_equal(post$coeftable, direct$coeftable, tolerance = 1e-14)
  expect_equal(post$bootstrap$draws, direct$bootstrap$draws, tolerance = 1e-14)
  expect_identical(names(post$se), names(coef(post)))

  # Switching away from bootstrap clears $bootstrap.
  back <- summary(direct, vcov = "hetero")
  expect_null(back$bootstrap)
  expect_error(confint(back, type = "bc"), "requires bootstrap inference", fixed = TRUE)

  # confint normal / percentile / bc at stored level (0.90) and new level (0.80).
  ci_n_90 <- confint(direct, level = 0.90, type = "normal")
  ci_p_90 <- confint(direct, level = 0.90, type = "percentile")
  ci_b_90 <- confint(direct, level = 0.90, type = "bc")
  expect_identical(names(ci_n_90), c("5 %", "95 %"))
  expect_equal(as.matrix(ci_n_90), unname(direct$bootstrap$ci_normal), tolerance = 1e-14, ignore_attr = TRUE)
  expect_equal(as.matrix(ci_p_90), unname(direct$bootstrap$ci_percentile), tolerance = 1e-14, ignore_attr = TRUE)
  expect_equal(as.matrix(ci_b_90), unname(direct$bootstrap$ci_bc), tolerance = 1e-14, ignore_attr = TRUE)

  ci_b_80 <- confint(direct, parm = "x2", level = 0.80, type = "bc")
  expect_identical(rownames(ci_b_80), "x2")
  expect_identical(names(ci_b_80), c("10 %", "90 %"))
  expect_lt(ci_b_80[1, 2] - ci_b_80[1, 1], ci_b_90["x2", 2] - ci_b_90["x2", 1])

  # bootstrap_summary()
  bs_tab <- bootstrap_summary(direct)
  expect_identical(rownames(bs_tab), c("x1", "x2"))
  expect_identical(names(bs_tab), c(
    "observed", "boot_mean", "bias", "se",
    "ci_normal_lo", "ci_normal_hi", "ci_pct_lo", "ci_pct_hi", "ci_bc_lo", "ci_bc_hi"
  ))
  expect_equal(bs_tab$observed, unname(coef(direct)))
  expect_equal(bs_tab$ci_bc_lo, ci_b_90[[1]], tolerance = 1e-14)
  bs_tab_80 <- bootstrap_summary(direct, level = 0.80)
  expect_equal(bs_tab_80["x2", "ci_bc_lo"], ci_b_80[1, 1], tolerance = 1e-14)

  # print & etable & tidy
  expect_output(print(direct), "Standard-errors: Bootstrap (cl, R=30)", fixed = TRUE)
  tab <- capture.output(print(etable(direct, post, back)))
  expect_true(any(grepl("Boot", tab, fixed = TRUE)))
  td <- fixreg:::tidy.fixreg(direct, conf.int = TRUE, conf.level = 0.90)
  expect_equal(td$conf.low, ci_n_90[[1]], tolerance = 1e-14)
})

test_that("invalid bootstrap specifications and unsupported combinations error clearly", {
  m <- feols(y ~ x1 + x2 | fe1, bs_d)
  m_bs <- feols(y ~ x1 + x2 | fe1, bs_d, vcov = bootstrap(reps = 20, seed = 1) ~ cl)
  m_log <- feglm(yb ~ x1 + x2 | fe1 + fe2, bs_d, family = "logit")
  bc <- biasCorr(m_log)

  expect_error(feols(y ~ x1, bs_d, vcov = bootstrap(reps = 1)), "reps", fixed = TRUE)
  expect_error(feols(y ~ x1, bs_d, vcov = bootstrap(level = 1)), "level", fixed = TRUE)
  expect_error(feols(y ~ x1, bs_d, vcov = bootstrap(level = 0)), "level", fixed = TRUE)
  expect_error(feols(y ~ x1, bs_d, vcov = bootstrap ~ cl + fe1), "number of variables", fixed = TRUE)
  expect_error(feols(y ~ x1, bs_d, vcov = bootstrap(strata = ~st + fe2)), "at most one stratification", fixed = TRUE)
  expect_error(confint(m, type = "percentile"), "requires bootstrap inference", fixed = TRUE)
  expect_error(confint(m, type = "bc"), "requires bootstrap inference", fixed = TRUE)
  expect_error(bootstrap_summary(m), "requires a model fitted with vcov = \"bootstrap\"", fixed = TRUE)
  expect_error(boottest(m_bs, param = "x1", B = 99), "not defined", fixed = TRUE)
  expect_error(summary(bc, vcov = "bootstrap"), "bootstrap is not available after bias correction", fixed = TRUE)
  expect_error(biasCorr(feglm(yb ~ x1 + x2 | fe1 + fe2, bs_d, family = "logit", vcov = bootstrap(reps = 15, seed = 1))),
    "bootstrap is not available after bias correction", fixed = TRUE)

  # M4: post-hoc bootstrap refit errors when NA values in new cluster alter the estimation sample
  d_na <- bs_d
  d_na$cl_na <- d_na$cl
  d_na$cl_na[1:3] <- NA
  m_na <- feols(y ~ x1 + x2 | fe1, d_na)
  expect_error(summary(m_na, vcov = bootstrap(reps = 15, seed = 1) ~ cl_na), "reproduce the model", fixed = TRUE)
})
