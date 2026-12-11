"""Shared latent factors: the MOFA+ stage and what the bundle says about the factors."""
import json
import os

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from tests.explorer_fixtures import make_run
from tools import design as dz
from tools import latent_factors as lf
from tools.explorer_bundle import factors as fac
from tools.explorer_bundle import stats as st
from tools.explorer_bundle.load import LatentFactorData, load_latent_factors


def _planted(rng, n=36):
    """Factor 1 shared, factor 2 only in mx, factor 3 only in tx."""
    Z = rng.normal(size=(n, 3))
    W1, W2 = rng.normal(size=(3, 300)), rng.normal(size=(3, 500))
    W1[1] = 0
    W2[2] = 0
    s = [f"s{i}" for i in range(n)]
    tx = pd.DataFrame((Z @ W1 + rng.normal(size=(n, 300))).T, index=[f"tx_{i}" for i in range(300)], columns=s)
    mx = pd.DataFrame((Z @ W2 + rng.normal(size=(n, 500))).T, index=[f"mx_{i}" for i in range(500)], columns=s)
    return Z, s, tx, mx


def test_planted_shared_and_specific_factors_are_recovered_with_missing_values():
    rng = np.random.default_rng(0)
    Z, s, tx, mx = _planted(rng)
    mx = mx.mask(rng.random(mx.shape) < 0.1).drop(columns=["s0", "s1"])   # missing values and a missing view
    res = lf.fit_latent_factors({"tx": tx, "mx": mx}, lf.settings({"n_restarts": 2}))
    assert res.factors.shape == (36, 3)
    corr = np.abs(np.corrcoef(Z.T, res.factors.loc[s].to_numpy().T)[:3, 3:])
    assert (corr.max(axis=1) > 0.95).all()
    match = corr.argmax(axis=1)                                   # true factor -> estimated factor
    names = res.factors.columns
    assert res.factor_class[names[match[0]]] == "shared"
    assert res.factor_class[names[match[1]]] == "mx-specific"
    assert res.factor_class[names[match[2]]] == "tx-specific"
    assert (res.stability > 0.9).all()
    assert list(names) == sorted(names, key=lambda f: -res.r2.loc[f].sum())   # ordered by variance explained


def test_settings_validation_and_feature_cap():
    assert lf.settings(None)["n_factors"] == 15
    with pytest.raises(ValueError, match="Unknown"):
        lf.settings({"factors": 3})
    with pytest.raises(ValueError, match="convergence"):
        lf.settings({"convergence": "very slow"})
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(size=(50, 10)) * np.arange(1, 51)[:, None])
    assert len(lf.select_view_features(df, 20)) == 20


def test_stage_writes_outputs_skips_unpaired_and_reuses_current_results(tmp_path):
    a = make_run(str(tmp_path), "network_modules", latent_factors=True)
    out = os.path.join(a, lf.OUTPUT_DIR)
    info = json.load(open(os.path.join(out, "training.json")))
    assert info["n_factors"] >= 2 and set(info["features_per_view"]) == {"tx", "mx"}
    for f in ("factors.csv", "variance_explained.csv", "weights_tx.csv", "weights_mx.csv", "model.hdf5"):
        assert os.path.exists(os.path.join(out, f))
    data = load_latent_factors(a)
    assert data.skipped is None and data.weights["tx"].index.str.startswith("tx_").all()
    mtime = os.path.getmtime(os.path.join(out, "factors.csv"))
    dirs = {"tx": os.path.join(os.path.dirname(a), "transcriptomics"),
            "mx": os.path.join(os.path.dirname(a), "metabolomics")}
    lf.run_stage(a, dirs, "paired", {"n_restarts": 2, "n_factors": 6})              # same settings: not refitted
    assert os.path.getmtime(os.path.join(out, "factors.csv")) == mtime
    info = lf.run_stage(a, dirs, "unpaired", {"n_restarts": 2, "n_factors": 6})
    assert "paired" in info["skipped"] and not os.path.exists(os.path.join(out, "factors.csv"))
    assert load_latent_factors(a).skipped


def test_between_within_df():
    block = np.repeat(np.arange(6), 4)
    trt = (block >= 3).astype(float)                  # between blocks
    time = np.tile([0, 1, 0, 1], 6).astype(float)     # within blocks
    X = np.column_stack([np.ones(24), trt, time])
    df_b, df_w, between = st.between_within_df(X, block)
    assert (df_b, df_w) == (6 - 2, 24 - 6 - 1) and between.tolist() == [True, True, False]
    assert st.contrast_df(np.array([0, 1, 0]), between, df_b, df_w) == df_b
    assert st.contrast_df(np.array([0, 0, 1]), between, df_b, df_w) == df_w
    assert st.between_within_df(X, None)[:2] == (21, 21)


def _nested_factor_series(rng, n_series=400, rho=0.8):
    """Null series for a between-block factor: 6 blocks (3 per level) x 4 samples, strong block effect."""
    blocks = np.repeat(np.arange(6), 4)
    meta = pd.DataFrame({"trt": np.where(blocks < 3, "a", "b"), "unit": [f"u{b}" for b in blocks]},
                        index=[f"s{i}" for i in range(24)])
    Y = (np.sqrt(rho) * rng.normal(size=(n_series, 6))[:, blocks] + np.sqrt(1 - rho) * rng.normal(size=(n_series, 24)))
    factors = pd.DataFrame(Y.T, index=meta.index, columns=[f"LF{k + 1}" for k in range(n_series)])
    return meta, factors


def test_factor_tests_are_calibrated_with_between_within_df():
    rng = np.random.default_rng(3)
    meta, factors = _nested_factor_series(rng)
    spec = dz.spec_from_config({"factors": ["trt"], "block": ["unit"]}, meta)
    data = LatentFactorData({"settings": {}}, factors=factors)
    assoc, r2, info = fac.factor_design_tests(data, spec, meta)
    p = assoc.loc[assoc["contrast"] == "b vs a", "p"].to_numpy()
    assert info["df_between"] == 4
    assert sps.kstest(p, "uniform").pvalue > 0.01
    # the same GLS t with the sample-level residual df (22) would be anti-conservative
    t = assoc.loc[assoc["contrast"] == "b vs a", "statistic"].to_numpy()
    assert np.mean(2 * sps.t.sf(np.abs(t), 22) < 0.05) > np.mean(p < 0.05) + 0.02
    assert set(r2["term"]) == {"design (all terms)", "trt", "block"}


def test_camera_on_weights_finds_a_set_loading_on_a_factor():
    rng = np.random.default_rng(4)
    samples = [f"s{i}" for i in range(20)]
    tx_ids = pd.Index([f"tx_f{i}" for i in range(300)])
    w = rng.normal(size=300)
    w[:15] += 4                                         # the planted set loads positively on LF1
    mx_ids = pd.Index([f"mx_f{i}" for i in range(200)])
    w_mx = rng.normal(size=200) * 1e-3
    w_mx[:15] += 4e-3                                   # tiny but "structured" weights where LF1 is inactive
    data = LatentFactorData({"settings": {"shared_min_r2": 0.02}},
                            factors=pd.DataFrame({"LF1": rng.normal(size=20)}, index=samples),
                            weights={"tx": pd.DataFrame({"LF1": w}, index=tx_ids),
                                     "mx": pd.DataFrame({"LF1": w_mx}, index=mx_ids)},
                            variance=pd.DataFrame({"tx": [0.3], "mx": [0.001]}, index=["LF1"]))
    assert fac.active_views(data) == {"LF1": ["tx"]}
    pairs = pd.DataFrame({"entity_id": ["kegg_module::M1"] * 15 + ["kegg_module::M2"] * 15 + ["kegg_module::M3"] * 15,
                          "feature_id": list(tx_ids[:15]) + list(tx_ids[100:115]) + list(mx_ids[:15])})
    tab = fac.factor_set_tests(data, {"term": pairs}, 3, joint=True)
    assert set(tab["dtype"]) == {"tx"}                  # not tested where the factor is inactive, no joint test
    tab = tab.set_index("entity_id")
    assert tab.at["kegg_module::M1", "direction"] == "Up" and tab.at["kegg_module::M1", "padj"] < 1e-4
    assert tab.at["kegg_module::M2", "p"] > 0.01
    data.variance.loc["LF1", "tx"] = 0.01               # active nowhere: the data type where it explains most
    assert fac.active_views(data) == {"LF1": ["tx"]}
