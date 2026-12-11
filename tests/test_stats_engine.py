"""The numpy limma implementation against R/limma reference values, plus null calibration.

Reference CSVs come from tests/fixtures/make_limma_reference.R (committed; R not needed).
"""
import os

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tools.explorer_bundle import settests as stt
from tools.explorer_bundle import stats as st

REF = os.path.join(os.path.dirname(__file__), "fixtures", "limma_reference")


def ref(name, **kw):
    return pd.read_csv(os.path.join(REF, f"{name}.csv"), index_col=0, **kw)


@pytest.fixture(scope="module")
def data():
    y = ref("y")
    targets = ref("targets")
    X = ref("design_additive").to_numpy(dtype=float)
    yc = ref("y_complete")
    return y, yc, targets, X


CM = {"trtB": np.array([0, 1, 0, 0.0]), "t3t2": np.array([0, 0, -1, 1.0])}


def test_ols_trend_matches_limma(data):
    y, _, _, X = data
    fit = st.ebayes(st.lm_fit(y.to_numpy(), X), trend=True)
    r = ref("ols_trend_fit")
    np.testing.assert_allclose(np.sqrt(fit.sigma2), r["sigma"], rtol=1e-8)
    np.testing.assert_allclose(fit.df_residual, r["df_residual"])
    np.testing.assert_allclose(fit.amean, r["Amean"], rtol=1e-10)
    np.testing.assert_allclose(fit.s2_post, r["s2_post"], rtol=1e-6)
    np.testing.assert_allclose(fit.s2_prior, r["s2_prior"], rtol=1e-6)
    np.testing.assert_allclose(fit.df_total, r["df_total"], rtol=1e-6)
    assert fit.df_prior == pytest.approx(ref("ols_trend_dfprior")["df_prior"].iloc[0], rel=1e-6)
    t = ref("ols_trend_tests")
    eff, tt, p = st.contrast_test(fit, CM["trtB"])
    np.testing.assert_allclose(eff, t["logFC_trtB"], rtol=1e-8)
    np.testing.assert_allclose(tt, t["t_trtB"], rtol=1e-6)
    np.testing.assert_allclose(p, t["p_trtB"], rtol=1e-5)
    # For features with missing values, limma's contrasts.fit approximates contrasts of several
    # coefficients with the complete-data coefficient correlation; ours is exact per feature
    # (checked in test_missing_values_use_observed_samples), so compare complete features here.
    complete = np.isfinite(y.to_numpy()).all(axis=1)
    _, tt, p = st.contrast_test(fit, CM["t3t2"])
    np.testing.assert_allclose(tt[complete], t["t_t3t2"][complete], rtol=1e-6)
    np.testing.assert_allclose(p[complete], t["p_t3t2"][complete], rtol=1e-5)
    F = ref("ols_trend_F_time")
    _, f, p = st.contrast_test(fit, np.array([[0, 0, 1, 0], [0, 0, 0, 1.0]]))
    np.testing.assert_allclose(f[complete], F["F"][complete], rtol=1e-6)
    np.testing.assert_allclose(p[complete], F["p"][complete], rtol=1e-5)


def test_ols_no_trend_matches_limma(data):
    y, _, _, X = data
    fit = st.ebayes(st.lm_fit(y.to_numpy(), X), trend=False)
    r = ref("ols_notrend_tests")
    prior = ref("ols_notrend_prior")
    assert fit.df_prior == pytest.approx(prior["df_prior"].iloc[0], rel=1e-6)
    np.testing.assert_allclose(fit.s2_post, r["s2_post"], rtol=1e-6)
    _, tt, p = st.contrast_test(fit, CM["trtB"])
    np.testing.assert_allclose(tt, r["t_trtB"], rtol=1e-6)
    np.testing.assert_allclose(p, r["p_trtB"], rtol=1e-5)


def test_duplicate_correlation_and_gls(data):
    _, yc, targets, X = data
    block = targets["subject"].to_numpy()
    rho_r = ref("dupcor_consensus")["consensus"].iloc[0]
    cons, rho = st.duplicate_correlation(yc.to_numpy(), X, block)
    assert cons == pytest.approx(rho_r, abs=0.01)
    at = ref("dupcor_atanh")["atanh_rho"].to_numpy()
    assert np.median(np.abs(np.arctanh(rho) - at)) < 0.02
    # GLS + trend with R's consensus correlation
    fit = st.ebayes(st.lm_fit(yc.to_numpy(), X, block=block, correlation=rho_r), trend=True)
    r = ref("block_trend_tests")
    np.testing.assert_allclose(np.sqrt(fit.sigma2), r["sigma"], rtol=1e-6)
    np.testing.assert_allclose(fit.s2_post, r["s2_post"], rtol=1e-6)
    for key, col in (("trtB", "trtB"), ("t3t2", "t3t2")):
        _, tt, p = st.contrast_test(fit, CM[key])
        np.testing.assert_allclose(tt, r[f"t_{col}"], rtol=1e-6)
        np.testing.assert_allclose(p, r[f"p_{col}"], rtol=1e-5)


def test_voom_matches_limma(data):
    _, _, targets, X = data
    counts = ref("counts").to_numpy(dtype=float)
    lib = ref("lib_size")["lib_size"].to_numpy(dtype=float)
    E, w = st.voom(counts, lib, X)
    np.testing.assert_allclose(E, ref("voom_E").to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(w, ref("voom_weights").to_numpy(), rtol=2e-3)
    fit = st.ebayes(st.lm_fit(E, X, weights=w), trend=False)
    _, tt, p = st.contrast_test(fit, CM["trtB"])
    r = ref("voom_tests")
    np.testing.assert_allclose(tt, r["t_trtB"], rtol=5e-3)
    _, wb = st.voom(counts, lib, X, block=targets["subject"].to_numpy(), correlation=0.3)
    np.testing.assert_allclose(wb, ref("voom_block_weights").to_numpy(), rtol=2e-3)
    cons, _ = st.duplicate_correlation(E, X, targets["subject"].to_numpy(), weights=wb)
    assert cons == pytest.approx(ref("voom_dupcor_consensus")["consensus"].iloc[0], abs=0.02)


def _sets(yc, y):
    s = pd.read_csv(os.path.join(REF, "sets.csv"))
    names = y.index.to_numpy()
    pos = {f: i for i, f in enumerate(yc.index)}
    out = {}
    for name, grp in s.groupby("set", sort=False):
        feats = names[grp["row"].to_numpy() - 1]
        out[name] = np.array([pos[f] for f in feats if f in pos], dtype=int)
    return out


@pytest.mark.parametrize("fixture,contrast,block,trend", [
    ("fry_trtB", "trtB", False, False),
    ("fry_block_t3t2", "t3t2", True, False),
    ("fry_trend_trtB", "trtB", False, True),
])
def test_fry_matches_limma(data, fixture, contrast, block, trend):
    y, yc, targets, X = data
    rho = ref("dupcor_consensus")["consensus"].iloc[0] if block else 0.0
    eff = stt.lm_effects(yc.to_numpy(), X, CM[contrast], block=targets["subject"].to_numpy() if block else None,
                         correlation=rho)
    cov = yc.to_numpy().mean(axis=1) if trend else None
    res = stt.fry(stt.standardize_effects(eff, cov), _sets(yc, y))
    r = ref(fixture)
    for name, row in r.iterrows():
        assert res[name].n == row["NGenes"]
        assert res[name].direction == row["Direction"]
        assert res[name].p == pytest.approx(row["PValue"], rel=1e-6)


def test_camera_matches_limma(data):
    y, yc, _, X = data
    eff = stt.lm_effects(yc.to_numpy(), X, CM["trtB"])
    res = stt.camera(stt.camera_stat(eff), _sets(yc, y))
    r = ref("camera_trtB")
    for name, row in r.iterrows():
        assert res[name].n == row["NGenes"]
        assert res[name].direction == row["Direction"]
        assert res[name].p == pytest.approx(row["PValue"], rel=1e-6)


def test_weighted_effects_match_unweighted_when_weights_equal(data):
    _, yc, _, X = data
    a = stt.lm_effects(yc.to_numpy()[:50], X, CM["trtB"])
    b = stt.lm_effects(yc.to_numpy()[:50], X, CM["trtB"], weights=np.ones((50, X.shape[0])))
    np.testing.assert_allclose(np.abs(a[:, 0]), np.abs(b[:, 0]), rtol=1e-8)
    np.testing.assert_allclose((a[:, 1:] ** 2).sum(1), (b[:, 1:] ** 2).sum(1), rtol=1e-8)


# ---- null calibration -----------------------------------------------------------------

def _repeated_null(G=3000, n_subj=12, n_time=4, rho=0.6, seed=1):
    rng = np.random.default_rng(seed)
    subj = np.repeat(np.arange(n_subj), n_time)
    trt = (subj >= n_subj // 2).astype(float)
    time = np.tile(np.arange(n_time), n_subj)
    X = np.column_stack([np.ones(len(subj)), trt] + [(time == k).astype(float) for k in range(1, n_time)])
    sd = rng.uniform(0.3, 1.5, G)
    u = rng.normal(size=(G, n_subj)) * np.sqrt(rho)
    e = rng.normal(size=(G, len(subj))) * np.sqrt(1 - rho)
    Y = (u[:, subj] + e) * sd[:, None] + rng.uniform(4, 12, G)[:, None]
    return Y, X, subj


def test_block_model_is_calibrated_and_naive_model_is_not():
    """Treatment varies between subjects; repeated samples are correlated. With the block,
    null p-values are uniform; ignoring it (one sample = one replicate) is anti-conservative."""
    Y, X, subj = _repeated_null()
    c = np.array([0, 1, 0, 0, 0.0])
    cons, _ = st.duplicate_correlation(Y, X, subj)
    assert cons == pytest.approx(0.6, abs=0.05)
    fit = st.ebayes(st.lm_fit(Y, X, block=subj, correlation=cons), trend=True)
    _, _, p = st.contrast_test(fit, c)
    assert stats.kstest(p, "uniform").pvalue > 0.01
    assert abs(np.mean(p < 0.05) - 0.05) < 0.015
    naive = st.ebayes(st.lm_fit(Y, X), trend=True)
    _, _, pn = st.contrast_test(naive, c)
    assert np.mean(pn < 0.05) > 0.12


def test_missing_values_use_observed_samples():
    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(10), np.repeat([0, 1.0], 5)])
    Y = rng.normal(size=(5, 10))
    Y[0, 0] = np.nan
    Y[1, 5:] = np.nan                      # group 1 entirely missing: contrast not estimable
    fit = st.ebayes(st.lm_fit(Y, X), trend=False)
    assert fit.df_residual[0] == 7 and fit.df_residual[2] == 8
    eff, t, p = st.contrast_test(fit, np.array([0, 1.0]))
    assert np.isfinite(t[0]) and np.isnan(t[1])
    ref_fit = st.lm_fit(Y[[0]][:, 1:], X[1:])
    assert eff[0] == pytest.approx(ref_fit.coef[0, 1])


def test_camera_controls_type_one_error_for_random_sets_under_the_null():
    """Independent null features: camera with the preset correlation (0.01) is near nominal for small
    random sets and conservative for large ones (it allows for a correlation that is not there), and a
    set that responds more than the rest is found."""
    rng = np.random.default_rng(8)
    X = np.column_stack([np.ones(12), np.repeat([0, 1.0], 6)])
    Y = rng.normal(size=(4000, 12)) * rng.uniform(0.5, 2, (4000, 1)) + 8
    stat = stt.camera_stat(stt.lm_effects(Y, X, np.array([0, 1.0])))
    rates = {}
    for size in (5, 20, 80):
        sets = {i: rng.choice(4000, size=size, replace=False) for i in range(1000)}
        rates[size] = np.mean([r.p < 0.05 for r in stt.camera(stat, sets).values()])
    assert 0.03 < rates[5] < 0.065 and all(r < 0.065 for r in rates.values()) and rates[80] < rates[5]
    Y[:20, 6:] += 1.5
    res = stt.camera(stt.camera_stat(stt.lm_effects(Y, X, np.array([0, 1.0]))), {"up": np.arange(20)})
    assert res["up"].direction == "Up" and res["up"].p < 1e-6


def test_joint_camera_compares_each_set_with_its_own_data_types():
    """A shift of a whole data type (every metabolite higher) must not make a set significant just
    because most of its members are metabolites."""
    rng = np.random.default_rng(13)
    tx, mx = rng.normal(0, 1, 2000), rng.normal(3, 1, 2000)
    sets = {"mixed": np.r_[rng.choice(2000, 10, replace=False), 2000 + rng.choice(2000, 40, replace=False)]}
    pooled = stt.camera(np.r_[tx, mx], sets)["mixed"]
    joint = stt.camera(np.r_[stt.standardize_by_type(tx), stt.standardize_by_type(mx)], sets)["mixed"]
    assert pooled.p < 0.01 and joint.p > 0.05
