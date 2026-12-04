"""Tests for nonparametric pairs and cluster bootstrap inference in fixreg (Python)."""

from __future__ import annotations

import io
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
import pytest

import fixreg


def _synth_data(n: int = 240, seed: int = 20261124) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c1 = np.arange(n) % 12
    reg = np.arange(n) // 80
    fe1 = ((np.arange(n) * 3) + (np.arange(n) // 7)) % 8
    fe2 = ((np.arange(n) * 5) + (np.arange(n) // 5) * 2) % 6
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    x1 = rng.normal(size=n) + 0.25 * np.sin(fe2)
    x2 = rng.normal(size=n) + 0.20 * np.cos(c1)
    u = rng.normal(size=n)
    endog = 0.7 * z1 - 0.4 * z2 + 0.25 * x1 + 0.45 * u + rng.normal(scale=0.35, size=n)
    fe_eff = 0.35 * np.sin(fe1) + 0.25 * np.cos(fe2) + 0.30 * np.sin(c1) + 0.15 * np.cos(reg)
    y = 0.8 + 0.85 * x1 - 0.55 * x2 + fe_eff + u
    y_iv = 0.3 + 0.95 * endog + 0.45 * x1 - 0.25 * x2 + fe_eff + u
    eta_p = -0.2 + 0.35 * x1 - 0.20 * x2 + 0.25 * np.sin(fe1)
    y_pois = rng.poisson(np.exp(np.clip(eta_p, -2, 2)))
    eta_l = 0.1 + 0.55 * x1 - 0.40 * x2 + 0.20 * np.sin(fe1)
    y_bin = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-eta_l))).astype(float)
    for idx in pd.Series(fe1).groupby(fe1).head(1).index:
        y_pois[idx] = max(y_pois[idx], 1)
        y_bin[idx] = 1.0 - y_bin[idx]
    for idx in pd.Series(fe2).groupby(fe2).head(1).index:
        y_pois[idx] = max(y_pois[idx], 1)
        y_bin[idx] = 1.0 - y_bin[idx]
    w = 0.5 + (np.arange(n) % 4) * 0.4
    fw = 1 + (np.arange(n) % 3)
    return pd.DataFrame(
        {
            "y": y,
            "y_iv": y_iv,
            "x1": x1,
            "x2": x2,
            "endog": endog,
            "z1": z1,
            "z2": z2,
            "c1": c1,
            "reg": reg,
            "fe1": fe1,
            "fe2": fe2,
            "y_pois": y_pois,
            "y_bin": y_bin,
            "w": w,
            "fw": fw,
        }
    )


def test_ols_pairs_cluster_strata_and_methods():
    df = _synth_data()
    m = fixreg.feols(
        "y ~ x1 + x2 | fe1 + fe2",
        df,
        vcov="bootstrap",
        vcov_kwargs={"reps": 25, "seed": 42, "strata": "reg", "level": 0.90},
        nthreads=2,
    )
    assert m._df_t is None
    assert m._bootstrap is not None
    assert m._bootstrap["reps_completed"] == 25
    assert m._bootstrap["seed"] == 42
    assert m._bootstrap["n_strata"] == 3
    np.testing.assert_allclose(m.se().to_numpy(), np.sqrt(np.diag(m._vcov)), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(m._bootstrap["se"], m.se().to_numpy(), rtol=1e-12, atol=1e-14)

    # Normal inference z-test consistency
    ci_90 = m.confint(alpha=0.10, ci_type="normal")
    np.testing.assert_allclose(ci_90.to_numpy(), m._bootstrap["ci_normal"], rtol=1e-12, atol=1e-14)
    ci_p = m.confint(alpha=0.10, ci_type="percentile")
    np.testing.assert_allclose(ci_p.to_numpy(), m._bootstrap["ci_percentile"], rtol=1e-12, atol=1e-14)
    ci_bc = m.confint(alpha=0.10, ci_type="bc")
    np.testing.assert_allclose(ci_bc.to_numpy(), m._bootstrap["ci_bc"], rtol=1e-12, atol=1e-14)

    # Custom alpha triggers recomputation via bootstrap_ci
    ci_bc_95 = m.confint(alpha=0.05, ci_type="bc")
    assert ci_bc_95.columns.tolist() == ["2.5%", "97.5%"]
    assert np.all(ci_bc_95["2.5%"].to_numpy() <= ci_bc["5.0%"].to_numpy() + 1e-12)
    assert np.all(ci_bc_95["97.5%"].to_numpy() >= ci_bc["95.0%"].to_numpy() - 1e-12)

    bs = m.bootstrap_summary()
    assert list(bs.columns) == [
        "Observed",
        "Bootstrap Mean",
        "Bias",
        "Std. Error",
        "CI Normal Lower",
        "CI Normal Upper",
        "CI Percentile Lower",
        "CI Percentile Upper",
        "CI BC Lower",
        "CI BC Upper",
    ]
    np.testing.assert_allclose(bs["Observed"].to_numpy(), m.coef().to_numpy(), rtol=1e-14, atol=1e-14)

    buf = io.StringIO()
    with redirect_stdout(buf):
        m.summary()
    assert "bootstrap" in buf.getvalue()
    tab = fixreg.etable(m)
    assert tab.loc[("stats", "S.E. type")].iloc[0] == "bootstrap"


def test_cluster_interaction_strata_and_determinism():
    df = _synth_data()
    m1 = fixreg.feols(
        "y ~ x1 + x2 | fe1 + fe2[w]",
        df,
        vcov={"bootstrap": "c1^reg"},
        vcov_kwargs={"reps": 20, "seed": 123, "strata": "reg^fe2"},
        nthreads=1,
    )
    m4 = fixreg.feols(
        "y ~ x1 + x2 | fe1 + fe2[w]",
        df,
        vcov={"bootstrap": "c1^reg"},
        vcov_kwargs={"reps": 20, "seed": 123, "strata": "reg^fe2"},
        nthreads=4,
    )
    np.testing.assert_allclose(m1._vcov, m4._vcov, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(m1._bootstrap["draws"], m4._bootstrap["draws"], rtol=1e-13, atol=1e-14)
    assert m1._is_clustered
    tab = fixreg.etable(m1)
    assert tab.loc[("stats", "S.E. type")].iloc[0] == "bootstrap: c1^reg"


def test_iv_poisson_logit_and_weights():
    df = _synth_data()
    iv = fixreg.feols(
        "y_iv ~ x1 + x2 | fe1 | endog ~ z1 + z2",
        df,
        vcov={"bootstrap": "c1"},
        vcov_kwargs={"reps": 20, "seed": 42, "strata": "reg"},
    )
    assert iv._df_t is None
    assert iv._bootstrap is not None
    assert "endog" in iv.coef().index
    assert iv._bootstrap["b_mean"].shape == (3,)
    np.testing.assert_allclose(
        np.cov(iv._bootstrap["draws"].T, ddof=1), iv._vcov, rtol=1e-12, atol=1e-14
    )
    np.testing.assert_allclose(
        iv._bootstrap["b_mean"] - iv.coef().to_numpy(), iv._bootstrap["bias"], rtol=1e-12, atol=1e-14
    )
    assert iv._model_1st_stage._bootstrap is not None

    # L9: wald_test defaults to chi2 under bootstrap and first_stage works
    wt = iv.wald_test()
    assert wt["pvalue"] == pytest.approx(
        float(fixreg._binding.pchisq_upper(np.array([float(wt["statistic"])]), iv._k)[0]), rel=1e-12
    )
    iv.first_stage()
    assert np.isfinite(iv._f_stat_1st_stage)

    pois = fixreg.fepois(
        "y_pois ~ x1 + x2 | fe1",
        df,
        vcov={"bootstrap": "c1"},
        vcov_kwargs={"reps": 20, "seed": 42},
    )
    assert pois._df_t is None
    assert pois.bootstrap_summary().shape == (2, 10)

    logit = fixreg.feglm(
        "y_bin ~ x1 + x2 | fe1",
        df,
        family="logit",
        vcov="bootstrap",
        vcov_kwargs={"reps": 20, "seed": 42, "strata": "reg"},
    )
    assert logit._df_t is None
    assert logit.confint(ci_type="percentile").shape == (2, 2)

    m_fw = fixreg.feols(
        "y ~ x1 + x2 | fe1",
        df,
        weights="fw",
        weights_type="fweights",
        vcov={"bootstrap": "c1"},
        vcov_kwargs={"reps": 15, "seed": 7},
    )
    assert m_fw._N == int(df["fw"].sum())

    with pytest.raises(ValueError, match="frequency weights"):
        fixreg.feols(
            "y ~ x1 + x2 | fe1",
            df,
            weights="fw",
            weights_type="fweights",
            vcov="bootstrap",
            vcov_kwargs={"reps": 15, "seed": 7},
        )


def test_posthoc_vcov_refit_matches_direct():
    df = _synth_data()
    base = fixreg.feols("y ~ x1 + x2 | fe1", df, vcov="iid")
    direct = fixreg.feols(
        "y ~ x1 + x2 | fe1",
        df,
        vcov={"bootstrap": "c1^reg"},
        vcov_kwargs={"reps": 20, "seed": 99, "strata": "reg", "level": 0.90},
    )
    base.vcov({"bootstrap": "c1^reg"}, vcov_kwargs={"reps": 20, "seed": 99, "strata": "reg", "level": 0.90})
    np.testing.assert_allclose(base._vcov, direct._vcov, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(
        base.confint(alpha=0.10, ci_type="bc").to_numpy(),
        direct.confint(alpha=0.10, ci_type="bc").to_numpy(),
        rtol=1e-13,
        atol=1e-14,
    )
    # Switching back to pairs bootstrap unclustered resets cluster
    base.vcov("bootstrap", vcov_kwargs={"reps": 20, "seed": 99})
    assert not base._is_clustered
    assert base._clustervar is None
    # Switching away clears _bootstrap
    base.vcov("iid")
    assert base._bootstrap is None
    with pytest.raises(ValueError, match="bootstrap_summary"):
        base.bootstrap_summary()


def test_bootstrap_validation_errors():
    df = _synth_data()
    with pytest.raises(ValueError, match="at most one cluster"):
        fixreg.feols("y ~ x1 | fe1", df, vcov={"bootstrap": "c1+reg"})
    with pytest.raises(ValueError, match="at most one strata"):
        fixreg.feols("y ~ x1 | fe1", df, vcov="bootstrap", vcov_kwargs={"strata": "c1+reg"})
    with pytest.raises(ValueError, match="reps"):
        fixreg.feols("y ~ x1 | fe1", df, vcov="bootstrap", vcov_kwargs={"reps": 1})
    with pytest.raises(ValueError, match="level"):
        fixreg.feols("y ~ x1 | fe1", df, vcov="bootstrap", vcov_kwargs={"level": 1.0})

    iid_m = fixreg.feols("y ~ x1 | fe1", df, vcov="iid")
    with pytest.raises(ValueError, match="bootstrap"):
        iid_m.confint(ci_type="bc")
    with pytest.raises(ValueError, match="ci_type"):
        iid_m.confint(ci_type="invalid")

    # N4: bootstrap kwargs rejected on non-bootstrap vcov
    with pytest.raises(ValueError, match="Bootstrap option 'reps'"):
        fixreg.feols("y ~ x1 | fe1", df, vcov="iid", vcov_kwargs={"reps": 20})
    with pytest.raises(ValueError, match="Bootstrap option 'strata'"):
        fixreg.feols("y ~ x1 | fe1", df, vcov="hetero", vcov_kwargs={"strata": "reg"})

    # M4: missing cluster/strata rejected cleanly; post-hoc refit also guards sample/coef mismatch
    df_na = df.copy()
    df_na["cl_na"] = df_na["c1"].astype(float)
    df_na["st_na"] = df_na["reg"].astype(float)
    df_na.loc[:2, "cl_na"] = np.nan
    df_na.loc[:2, "st_na"] = np.nan
    base_na = fixreg.feols("y ~ x1 + x2 | fe1", df_na, vcov="iid")
    with pytest.raises(ValueError, match="missing values in the cluster variable"):
        base_na.vcov({"bootstrap": "cl_na"}, vcov_kwargs={"reps": 15, "seed": 1})
    with pytest.raises(ValueError, match="missing values in the strata variable"):
        base_na.vcov("bootstrap", vcov_kwargs={"reps": 15, "seed": 1, "strata": "st_na"})

    from dataclasses import replace as _replace
    from fixreg._vcov import parse_vcov

    spec_clean = parse_vcov({"bootstrap": "c1"}, {"reps": 15, "seed": 1}, columns=list(df.columns))
    base_clean = fixreg.feols("y ~ x1 + x2 | fe1", df, vcov="iid")
    y_orig = np.array(base_clean._design.y, dtype=float, copy=True)

    y_na = y_orig.copy()
    y_na[0] = np.nan
    base_clean._design = _replace(base_clean._design, y=y_na)
    with pytest.raises(ValueError, match="did not reproduce"):
        base_clean._refit_vcov(spec_clean, df)

    y_shift = y_orig + 10.0 * df["x1"].to_numpy()
    base_clean._design = _replace(base_clean._design, y=y_shift)
    with pytest.raises(ValueError, match="did not reproduce"):
        base_clean._refit_vcov(spec_clean, df)
