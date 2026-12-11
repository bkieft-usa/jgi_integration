import logging
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tools import preprocessing as prep

GROUPS = ["A", "B", "C", "D"]
REPS = 3
SAMPLES = [f"{g}_{r}" for g in GROUPS for r in range(REPS)]
SAMPLE_TO_GROUP = {s: s.split("_")[0] for s in SAMPLES}
COND_EFFECT = {"A": -1.5, "B": -0.5, "C": 0.5, "D": 1.5}
N_SIGNAL = 30
N_NULL = {"tx": 270, "mx": 170, "px": 120}


def _beta(rng, n_total):
    beta = np.zeros(n_total)
    beta[:N_SIGNAL] = rng.choice([-1.0, 1.0], N_SIGNAL)
    return beta


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(7)
    n = len(SAMPLES)
    latent = np.array([COND_EFFECT[SAMPLE_TO_GROUP[s]] for s in SAMPLES]) + rng.normal(0, 0.05, n)
    depth = np.exp(rng.normal(0, 0.4, n))  # shared biomass artifact across data types
    true_sf = {t: depth * np.exp(rng.normal(0, 0.1, n)) for t in ("tx", "mx", "px")}

    out = {"latent": latent, "true_sf": true_sf}
    n_tx = N_SIGNAL + N_NULL["tx"]
    base = rng.lognormal(6, 1, n_tx)
    mu = base[:, None] * 2 ** (_beta(rng, n_tx)[:, None] * latent[None, :]) * true_sf["tx"][None, :]
    out["tx"] = pd.DataFrame(rng.poisson(mu), index=[f"tx_g{i}" for i in range(n_tx)], columns=SAMPLES)

    for t, polarity in (("mx", True), ("px", False)):
        n_f = N_SIGNAL + N_NULL[t]
        base = rng.lognormal(12, 1, n_f)
        vals = (base[:, None] * 2 ** (_beta(rng, n_f)[:, None] * latent[None, :])
                * true_sf[t][None, :] * np.exp(rng.normal(0, 0.15, (n_f, n))))
        vals[vals < 2e4] = 0.0  # detection limit
        names = [f"{t}_f{i}" + (("_positive" if i % 2 else "_negative") if polarity else "") for i in range(n_f)]
        out[t] = pd.DataFrame(vals, index=names, columns=SAMPLES)
    return out


def _centered_log(x):
    x = np.log(np.asarray(x, dtype=float))
    return x - x.mean()


def _feature_number(name):
    return int(re.search(r"_[fg](\d+)", name).group(1))


def _mean_null_cross_corr(rep_a, rep_b, n_signal=N_SIGNAL):
    a = rep_a.iloc[n_signal:].to_numpy()
    b = rep_b.iloc[n_signal:].to_numpy()
    a = (a - a.mean(1, keepdims=True)) / a.std(1, keepdims=True).clip(1e-9)
    b = (b - b.mean(1, keepdims=True)) / b.std(1, keepdims=True).clip(1e-9)
    return float(np.abs(a @ b.T / a.shape[1]).mean())


BASE_PARAMS = {
    "filtering": {"presence_min_percent": 50, "magnitude_min_mean": 1},
    "outlier_filter": {"method": "grubbs", "params": {"alpha": 0.01}},
}


def _voom(counts):
    libsize = counts.sum(axis=0)
    return np.log2((counts + 0.5) / (libsize + 1) * 1e6)


def _run(synthetic, types, tx_state, params=None):
    params = params or BASE_PARAMS
    results = {}
    for t in types:
        data = synthetic[t]
        state = "raw"
        if t == "tx" and tx_state == "prenormalized":
            data, state = _voom(synthetic["tx"]), "prenormalized"
        results[t] = prep.preprocess_dataset(data, t, state, params, SAMPLE_TO_GROUP, dataset_name=t)
    return results


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

def test_size_factors_recovered(synthetic):
    for t in ("tx", "mx", "px"):
        sf = prep.median_of_ratios_size_factors(synthetic[t]) if t == "tx" else prep.pqn_size_factors(synthetic[t])
        assert np.corrcoef(np.log(sf.to_numpy()), _centered_log(synthetic["true_sf"][t]))[0, 1] > 0.98


def test_median_of_ratios_poscounts_fallback():
    rng = np.random.default_rng(0)
    counts = pd.DataFrame(rng.poisson(0.7, (200, 8)) * 20, columns=list("abcdefgh"))
    counts.iloc[:, 0] *= 3
    sf = prep.median_of_ratios_size_factors(counts)
    assert np.isclose(np.exp(np.log(sf).mean()), 1.0)
    assert sf["a"] > sf.drop("a").max()


def test_polarity_groups_and_per_polarity_normalization():
    rng = np.random.default_rng(1)
    base = rng.lognormal(10, 1, (120, 6))
    depth_pos = np.array([1, 1, 1, 2, 2, 2.0])
    depth_neg = np.array([1, 2, 1, 2, 1, 2.0])
    df = pd.DataFrame(np.vstack([base[:60] * depth_pos, base[60:] * depth_neg]),
                      index=[f"mx_{i}_positive" for i in range(60)] + [f"mx_{i}_negative" for i in range(60)])
    norm, factors = prep.normalize_samples(df, "pqn", "mx")
    assert set(factors.columns) == {"positive", "negative"}
    pos = norm.iloc[:60].median(axis=0)
    neg = norm.iloc[60:].median(axis=0)
    assert pos.std() / pos.mean() < 0.15 and neg.std() / neg.mean() < 0.15


def test_multichromatography_features_are_grouped_by_chromatography_and_polarity():
    df = pd.DataFrame(
        [[2, 4], [4, 8], [20, 10], [40, 20]],
        index=[
            "mx_1_hilic_pos",
            "mx_2_c18_pos",
            "mx_3_hilic_neg",
            "mx_4_c18_neg",
        ],
        columns=["sample_a", "sample_b"],
    )

    _, factors = prep.normalize_samples(df, "median", "mx")

    assert set(factors.columns) == {
        "hilic_positive",
        "c18_positive",
        "hilic_negative",
        "c18_negative",
    }


def test_raw_filters_semantics():
    df = pd.DataFrame([[0, 0, 0, 10], [5, 5, 0, 0], [100, 100, 100, 100], [1, 1, 1, 1]],
                      index=["a", "b", "c", "d"], columns=list("wxyz"))
    out = prep.filter_features(df, "raw", presence_min_percent=50, magnitude_min_mean=1)
    assert list(out.index) == ["b", "c"]  # d has mean exactly 1 (not > 1); a is present in only 25%
    assert list(prep.filter_features(df, "raw", presence_min_percent=50).index) == ["b", "c", "d"]
    assert prep.filter_features(df, "raw").shape == df.shape
    assert prep.filter_features(df, "prenormalized", presence_min_percent=99, magnitude_min_mean=1e9).shape == df.shape


def _counts(seed=11, n_genes=400, n_samples=6):
    rng = np.random.default_rng(seed)
    depth = np.exp(rng.normal(0, 0.5, n_samples))
    mu = rng.lognormal(4, 1.5, n_genes)[:, None] * depth[None, :]
    return pd.DataFrame(rng.poisson(mu), index=[f"tx_g{i}" for i in range(n_genes)],
                        columns=[f"s{j}" for j in range(n_samples)])


def test_log2_cpm_matches_voom_formula():
    counts = _counts()
    res = prep.normalize_and_transform(counts, "tx", "raw", "linear", normalization_method="median_of_ratios")
    sf = prep.median_of_ratios_size_factors(counts)
    N = sf * np.exp(np.log(counts.sum(axis=0)).mean())
    expected = np.log2((counts + 0.5) / (N + 1) * 1e6)
    pd.testing.assert_frame_equal(res["log"], expected)
    np.testing.assert_allclose(res["effective_library_size"].to_numpy(), N.to_numpy())
    assert res["effective_library_size"].name == "effective_library_size"
    assert res["effective_library_size"].index.name == "sample"
    assert res["detected"].equals(counts > 0)
    # tic size factors make N the raw library size: classic voom log-CPM
    tic = prep.normalize_and_transform(counts, "tx", "raw", "linear", normalization_method="tic")
    pd.testing.assert_frame_equal(tic["log"], _voom(counts.astype(float)))
    # full log2 units: a four-fold count difference is 2 log2 units
    two = pd.DataFrame({"a": [1000.0] * 50, "b": [1000.0] * 49 + [4000.0]})
    logm = prep.normalize_and_transform(two, "tx", "raw", "linear", normalization_method="none")["log"]
    assert abs((logm["b"] - logm["a"]).iloc[-1] - 2.0) < 0.01


def test_log2_cpm_default_and_prenormalized_linear_tx(synthetic):
    res = prep.preprocess_dataset(synthetic["tx"], "tx", "raw", BASE_PARAMS, SAMPLE_TO_GROUP, dataset_name="tx")
    assert np.isfinite(res["log"].to_numpy()).all()
    filtered = res["filtered"].astype(float)
    N = res["effective_library_size"]
    pd.testing.assert_frame_equal(res["log"], np.log2((filtered + 0.5) / (N + 1) * 1e6))
    # prenormalized linear tx: log2-CPM without re-normalization and no effective library sizes
    pre = prep.normalize_and_transform(synthetic["tx"], "tx", "prenormalized", "linear")
    assert pre["effective_library_size"] is None
    G = np.exp(np.log(synthetic["tx"].sum(axis=0)).mean())
    pd.testing.assert_frame_equal(pre["log"], np.log2((synthetic["tx"].astype(float) + 0.5) / (G + 1) * 1e6))
    # mx/px never get effective library sizes
    mx = prep.preprocess_dataset(synthetic["mx"], "mx", "raw", BASE_PARAMS, SAMPLE_TO_GROUP, dataset_name="mx")
    assert mx["effective_library_size"] is None


def test_non_detects_set_to_two_thirds_of_each_table_minimum():
    """Each mx table (chromatography/polarity) has its own detection limit, so its own floor."""
    idx = ["mx_a_hilic_pos", "mx_b_hilic_pos", "mx_c_c18_neg", "mx_d_c18_neg", "mx_e_c18_neg"]
    lin = pd.DataFrame([[100.0, 0.0, 300.0], [50.0, 80.0, 0.0], [9.0, np.nan, 12.0], [0.0, 0.0, 0.0],
                        [30.0, 40.0, 60.0]], index=idx, columns=["s1", "s2", "s3"])
    out = prep.fill_non_detects(lin, "mx")
    assert list(out.index) == ["mx_a_hilic_pos", "mx_b_hilic_pos", "mx_c_c18_neg", "mx_e_c18_neg"]  # never detected
    assert out.at["mx_a_hilic_pos", "s2"] == out.at["mx_b_hilic_pos", "s3"] == pytest.approx(np.log2(2 / 3 * 50))
    assert out.at["mx_c_c18_neg", "s2"] == pytest.approx(np.log2(2 / 3 * 9))
    detected = (lin.loc[out.index] > 0).to_numpy()
    np.testing.assert_allclose(out.to_numpy()[detected], np.log2(lin.loc[out.index].to_numpy()[detected]))
    assert prep.fill_non_detects(lin, "mx", fraction=0.5).at["mx_c_c18_neg", "s2"] == pytest.approx(np.log2(4.5))


def test_feature_absent_in_one_group_sits_at_the_table_floor(synthetic):
    data = synthetic["mx"].copy()
    target = data.index[data.gt(0).all(axis=1)][0]
    group_a = ["A_0", "A_1", "A_2"]
    data.loc[target, group_a] = 0.0
    res = prep.preprocess_dataset(data, "mx", "raw", {}, SAMPLE_TO_GROUP, dataset_name="mx")
    logd, det = res["log"], res["detected"]
    table = [i for i in logd.index if i.rsplit("_", 1)[1] == target.rsplit("_", 1)[1]]
    floor = np.log2(2 / 3) + logd.loc[table].where(det.loc[table]).min().min()
    assert np.allclose(logd.loc[target, group_a], floor)                 # one floor per table, no randomness
    assert np.allclose(logd.loc[table].where(~det.loc[table]).stack(), floor)
    assert det.loc[target, group_a].sum() == 0
    raw_positive = res["filtered"].loc[logd.index] > 0                   # every zero is flagged as not detected
    assert (det.to_numpy() == raw_positive.to_numpy()).all()
    again = prep.preprocess_dataset(data, "mx", "raw", {}, SAMPLE_TO_GROUP, dataset_name="mx")
    pd.testing.assert_frame_equal(logd, again["log"])


def test_imputation_config_is_validated(synthetic):
    with pytest.raises(ValueError):
        prep.preprocess_dataset(synthetic["mx"], "mx", "raw", {"imputation": {"method": "min"}}, SAMPLE_TO_GROUP, dataset_name="mx")
    for removed in ({"q": 0.01}, {"method": "minprob"}, {"seed": 1}):           # MinProb was removed
        with pytest.raises(ValueError, match="MinProb was removed"):
            prep.preprocess_dataset(synthetic["mx"], "mx", "raw", {"imputation": removed}, SAMPLE_TO_GROUP,
                                    dataset_name="mx")
    with pytest.raises(ValueError, match="fraction"):
        prep.preprocess_dataset(synthetic["mx"], "mx", "raw", {"imputation": {"fraction": 1.5}}, SAMPLE_TO_GROUP,
                                dataset_name="mx")


def test_recenter_samples_raises_on_raw_input():
    with pytest.raises(ValueError, match="recenter_samples"):
        prep.normalize_and_transform(_counts(), "tx", "raw", "linear", recenter_samples=True)


def test_recenter_samples_per_group_on_detected_values():
    rng = np.random.default_rng(13)
    n, cols = 200, [f"s{j}" for j in range(6)]
    pos = rng.normal(14, 2, (n, 1)) + rng.normal(0, 0.3, (n, 6)) + np.array([0, 1, 2, 0, 1, 2.0])
    neg = rng.normal(12, 2, (n, 1)) + rng.normal(0, 0.3, (n, 6)) + np.array([2, 0, 1, 0, 2, 1.0])
    index = [f"mx_{i}_hilic_pos" for i in range(n)] + [f"mx_{i}_hilic_neg" for i in range(n)]
    linear = pd.DataFrame(2.0 ** np.vstack([pos, neg]), columns=cols, index=index)
    linear.iloc[: n // 2, 0] = 0.0  # sample s0 loses half of its positive-mode features (imputed low)
    res = prep.normalize_and_transform(linear, "mx", "prenormalized", "linear", recenter_samples=True)
    detected_log = res["log"].where(res["detected"].astype(bool))
    for suffix in ("_pos", "_neg"):
        medians = detected_log.loc[detected_log.index.str.endswith(suffix)].median(axis=0)
        assert medians.max() - medians.min() < 1e-9


def test_outlier_filter_drops_inconsistent_replicate_keeps_group_shift():
    rng = np.random.default_rng(14)
    cols = [f"{g}_{r}" for g in "ABCD" for r in range(3)]
    groups = {c: c.split("_")[0] for c in cols}
    data = pd.DataFrame(rng.normal(10, 0.2, (4, 12)), index=["spike", "shift", "spike_in_shift", "noise"],
                        columns=cols)
    data.loc["spike", "B_1"] += 3.0                                   # one replicate disagrees with its group
    data.loc["shift", ["B_0", "B_1", "B_2"]] += 6.0                  # a real group difference
    data.loc["spike_in_shift", ["B_0", "B_1", "B_2", "D_0", "D_1", "D_2"]] += 6.0
    data.loc["spike_in_shift", "D_2"] += 3.0                          # a bad replicate within a large effect
    res = prep.replicate_outlier_pvalues(data, groups)
    assert res.loc["spike", "sample"] == "B_1" and res.loc["spike_in_shift", "sample"] == "D_2"
    out = prep.run_outlier_filter(data, BASE_PARAMS, groups, "px")
    assert list(out.index) == ["shift", "noise"]
    assert prep.run_outlier_filter(data, {"outlier_filter": {"method": "none"}}, groups, "px").shape == data.shape
    assert prep.run_outlier_filter(data, {}, groups, "px").shape == data.shape
    with pytest.raises(ValueError):
        prep.run_outlier_filter(data, {"outlier_filter": {"method": "sd"}}, groups, "px")


def test_outlier_filter_ignores_group_means_and_spread():
    """The statistic reads only the direction of the residuals from the group means, so group effects and
    the size of the replicate spread leave it unchanged (it is independent of the tests of the means)."""
    rng = np.random.default_rng(17)
    cols = [f"{g}_{r}" for g in "ABCDE" for r in range(3)]
    groups = {c: c.split("_")[0] for c in cols}
    data = pd.DataFrame(rng.normal(size=(500, 15)), columns=cols)
    effects = pd.DataFrame(np.repeat(rng.normal(0, 5, (500, 5)), 3, axis=1), columns=cols)
    base = prep.replicate_outlier_pvalues(data, groups)
    shifted = prep.replicate_outlier_pvalues(data * 7.0 + effects, groups)
    np.testing.assert_allclose(base["p"], shifted["p"], rtol=1e-8, atol=1e-12)
    assert (base["sample"] == shifted["sample"]).all()


def test_outlier_filter_single_samples_missing_values_and_too_few_replicates(caplog):
    rng = np.random.default_rng(18)
    cols = [f"{g}_{r}" for g in "ABC" for r in range(3)] + ["solo"]
    groups = {c: c.split("_")[0] for c in cols if c != "solo"} | {"solo": "S"}
    data = pd.DataFrame(rng.normal(10, 0.2, (3, 10)), index=["solo_up", "nan", "flat"], columns=cols)
    data.loc["solo_up", "solo"] += 8.0             # a group of one has no replicates to disagree with
    data.loc["nan", ["A_0", "B_2"]] = np.nan       # missing values are left out
    data.loc["flat"] = 10.0
    res = prep.replicate_outlier_pvalues(data, groups)
    assert res.loc["solo_up", "sample"] != "solo" and res.loc["solo_up", "p"] > 0.01
    assert 0 < res.loc["nan", "p"] <= 1 and res.loc["flat", "p"] == 1.0
    unlabeled = prep.replicate_outlier_pvalues(data, {c: g for c, g in groups.items() if c != "solo"})
    np.testing.assert_allclose(unlabeled["p"], res["p"])
    two = pd.DataFrame(rng.normal(size=(5, 3)), columns=["a", "b", "c"])
    with caplog.at_level(logging.WARNING):
        assert prep.filter_replicate_outliers(two, {"a": "x", "b": "x", "c": "y"}).shape == two.shape
    assert "too few replicates" in caplog.text


def test_outlier_filter_leaves_out_absent_groups_and_names_a_shifted_sample(caplog):
    rng = np.random.default_rng(20)
    cols = [f"{g}_{r}" for g in "ABCD" for r in range(3)]
    groups = {c: c.split("_")[0] for c in cols}
    data = pd.DataFrame(rng.normal(10, 0.1, (2, 12)), index=["absent", "dropout"], columns=cols)
    data.loc["absent", ["A_0", "A_1", "A_2"]] = [-4.0, 1.0, 1.1]   # zero counts: floors set by library size
    data.loc["dropout", "B_2"] = 3.0                                 # not detected while B_0 and B_1 were
    detected = pd.DataFrame(1, index=data.index, columns=cols)
    detected.loc["absent", ["A_0", "A_1", "A_2"]] = 0
    detected.loc["dropout", "B_2"] = 0
    p = prep.replicate_outlier_pvalues(data, groups, detected)["p"]
    assert p["absent"] > 0.01 and p["dropout"] < 0.01
    assert prep.replicate_outlier_pvalues(data, groups)["p"]["absent"] < 0.01       # judged without the mask
    shifted = pd.DataFrame(rng.normal(10, 0.1, (200, 12)), columns=cols)
    shifted["C_1"] -= 3.0                                            # a whole sample is off
    with caplog.at_level(logging.WARNING):
        out = prep.filter_replicate_outliers(shifted, groups, 0.01)
    assert len(out) < 20 and "'C_1' is the outlying replicate" in caplog.text


def test_outlier_threshold_removes_about_alpha_of_clean_features():
    rng = np.random.default_rng(16)
    for n_groups, reps in ((1, 6), (1, 36), (4, 3), (12, 3), (2, 6)):
        cols = [f"g{g}_{r}" for g in range(n_groups) for r in range(reps)]
        clean = pd.DataFrame(rng.normal(size=(20000, len(cols))), columns=cols)
        out = prep.filter_replicate_outliers(clean, {c: c.split("_")[0] for c in cols}, alpha=0.01)
        assert abs(1 - len(out) / len(clean) - 0.01) < 0.005, (n_groups, reps)


def test_outlier_filter_with_one_group_is_grubbs_test():
    from scipy import stats
    rng = np.random.default_rng(19)
    n, alpha = 12, 0.01
    t = stats.t.isf(alpha / (2 * n), n - 2)
    g_crit = (n - 1) / np.sqrt(n) * np.sqrt(t * t / (n - 2 + t * t))
    data = pd.DataFrame(rng.normal(size=(5000, n)), columns=[f"s{i}" for i in range(n)])
    data.iloc[:500, 0] += 7.0
    grubbs = (data.sub(data.mean(axis=1), axis=0).abs().max(axis=1) / data.std(axis=1)) > g_crit
    p = prep.replicate_outlier_pvalues(data, {c: "all" for c in data.columns})["p"]
    assert ((p < alpha) == grubbs).all() and grubbs.iloc[:500].mean() > 0.9


def test_unpaired_guard_on_number_of_conditions(caplog):
    rng = np.random.default_rng(15)

    def data_for(n_groups):
        cols = [f"G{g}_{r}" for g in range(n_groups) for r in range(3)]
        return pd.DataFrame(rng.normal(0, 1, (20, len(cols))), columns=cols), {c: c.split("_")[0] for c in cols}

    for k in (2, 3):
        df, groups = data_for(k)
        with pytest.raises(ValueError, match="at least 4 conditions"):
            prep.represent(df, "unpaired", groups)
    df, groups = data_for(4)
    with caplog.at_level(logging.WARNING):
        assert prep.represent(df, "unpaired", groups).shape == (20, 4)
    assert "only 4 conditions" in caplog.text
    caplog.clear()
    df, groups = data_for(8)
    with caplog.at_level(logging.WARNING):
        prep.represent(df, "unpaired", groups)
    assert "conditions" not in caplog.text


def test_select_features_budget_uses_max_features(tmp_path):
    hlp = pytest.importorskip("tools.helpers")
    rng = np.random.default_rng(16)
    cols = [f"s{j}" for j in range(8)]
    blocks = {t: pd.DataFrame(rng.normal(10, rng.uniform(0.1, 2, (n, 1)), (n, 8)), columns=cols,
                              index=[f"f{i}" for i in range(n)]) for t, n in (("tx", 60), ("mx", 40))}
    datasets = [SimpleNamespace(dataset_name=t, outlier_filtered_data=df) for t, df in blocks.items()]
    integrated = pd.concat([prep.zscore_samples(df.set_axis([f"{t}_{i}" for i in df.index]))
                            for t, df in blocks.items()])
    config = {"method": "variance", "params": {"max_features": 30, "block_scale": False}}
    out = hlp.perform_feature_selection(integrated, None, config, output_dir=str(tmp_path),
                                        output_filename="selected.csv", datasets=datasets)
    assert out.shape[0] == 30
    assert out.index.str.startswith("tx_").sum() == 15 and out.index.str.startswith("mx_").sum() == 15
    # the most variable features of each block (mean-adjusted) are the ones kept
    top_mx = prep.variance_score(blocks["mx"]).sort_values(ascending=False).index[:15]
    assert set(out.index[out.index.str.startswith("mx_")]) == {f"mx_{i}" for i in top_mx}
    config["params"]["max_features"] = 1000
    out = hlp.perform_feature_selection(integrated, None, config, output_dir=str(tmp_path),
                                        output_filename="selected.csv", datasets=datasets)
    assert out.shape[0] == 100


def test_detect_scales():
    rng = np.random.default_rng(4)
    counts = pd.DataFrame(rng.poisson(rng.lognormal(5, 1, (300, 1)), (300, 10)))
    assert prep.inspect_input(counts, "tx", "raw")["detected_scale"] == "linear"
    heights = pd.DataFrame(rng.lognormal(11, 1, (200, 10)))
    assert prep.inspect_input(heights, "mx", "raw")["detected_scale"] == "linear"
    assert prep.inspect_input(np.log2(heights), "mx", "prenormalized")["detected_scale"] == "log"
    assert prep.inspect_input(np.log2(counts + 1), "tx", "prenormalized")["detected_scale"] == "log"
    assert prep.inspect_input(_voom(counts), "tx", "prenormalized")["detected_scale"] == "log"
    assert prep.inspect_input(counts, "tx", "prenormalized")["detected_scale"] == "linear"
    z = prep.zscore_samples(np.log2(heights))
    assert prep.inspect_input(z, "mx", "prenormalized")["detected_scale"] == "scaled"


def test_raw_validation_errors():
    rng = np.random.default_rng(5)
    counts = pd.DataFrame(rng.poisson(50, (100, 6)))
    with pytest.raises(ValueError):
        prep.inspect_input(counts - 60, "tx", "raw")
    with pytest.raises(ValueError):
        prep.inspect_input(np.log2(counts + 1.5), "tx", "raw")


def test_robust_zscore_and_block_scale():
    rng = np.random.default_rng(6)
    data = pd.DataFrame(rng.normal(0, 1, (20, 12)), index=[f"tx_{i}" for i in range(20)])
    z = prep.zscore_samples(data)
    assert np.allclose(z.mean(axis=1), 0) and np.allclose(z.std(axis=1, ddof=1), 1)
    assert np.isfinite(prep.zscore_samples(data, robust=True)).all().all()
    both = pd.concat([z, prep.zscore_samples(pd.DataFrame(rng.normal(0, 1, (80, 12)), index=[f"mx_{i}" for i in range(80)]))])
    scaled, weights = prep.block_scale(both, ("tx_", "mx_"))
    var_tx = (scaled.loc[scaled.index.str.startswith("tx_")] ** 2).sum().sum()
    var_mx = (scaled.loc[scaled.index.str.startswith("mx_")] ** 2).sum().sum()
    assert np.isclose(var_tx, var_mx)
    assert weights["tx_"] > weights["mx_"]


# ---------------------------------------------------------------------------
# Scenario tests: (a) tx+mx+px raw, (b) tx+mx raw, (c) voom tx + mx raw; paired and unpaired
# ---------------------------------------------------------------------------

SCENARIOS = {
    "a_tx_mx_px_raw": (("tx", "mx", "px"), "raw"),
    "b_tx_mx_raw": (("tx", "mx"), "raw"),
    "c_tx_voom_mx_raw": (("tx", "mx"), "prenormalized"),
}


@pytest.mark.parametrize("pairing", prep.PAIRINGS)
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_scenarios(synthetic, scenario, pairing):
    types, tx_state = SCENARIOS[scenario]
    res = _run(synthetic, types, tx_state)

    # mx/px: no zeros or missing values after normalization + imputation + log
    for t in types:
        if t != "tx":
            assert np.isfinite(res[t]["log"].to_numpy()).all()
            assert res[t]["detected"].to_numpy().mean() < 1.0  # zeros were detected as missing

    if tx_state == "prenormalized":
        assert res["tx"]["report"]["detected_scale"] == "log"
        pd.testing.assert_frame_equal(res["tx"]["log"], _voom(synthetic["tx"]).loc[res["tx"]["log"].index])
        assert res["tx"]["filtered"].shape == synthetic["tx"].shape  # raw filters never run
    assert res["mx"]["report"]["detected_scale"] == "linear"

    reps = {t: prep.represent(res[t]["outlier_filtered"], pairing, SAMPLE_TO_GROUP) for t in types}
    expected_cols = sorted(SAMPLES) if pairing == "paired" else sorted(GROUPS)
    for t in types:
        assert sorted(reps[t].columns) == expected_cols
        assert np.allclose(reps[t].mean(axis=1), 0, atol=1e-8)

    # planted shared signal is recoverable in every data type
    target = (np.array([COND_EFFECT[SAMPLE_TO_GROUP[s]] for s in reps["tx"].columns]) if pairing == "paired"
              else np.array([COND_EFFECT[g] for g in reps["tx"].columns]))
    for t in types:
        ids = [i for i in reps[t].index if _feature_number(i) < N_SIGNAL]
        assert len(ids) >= N_SIGNAL * 0.8
        cors = [abs(np.corrcoef(reps[t].loc[i].to_numpy(), target)[0, 1]) for i in ids]
        assert np.median(cors) > 0.9


def test_depth_artifact_not_inflating_cross_datatype_correlation(synthetic):
    """A shared depth artifact induces cross-data-type correlation among null features unless samples
    are normalized (median-of-ratios for tx counts, PQN for mx peak heights)."""
    def null_corr(methods):
        reps = {}
        for t in ("tx", "mx"):
            params = {"filtering": {"presence_min_percent": 50}, "normalization_method": methods[t]}
            res = prep.preprocess_dataset(synthetic[t], t, "raw", params, SAMPLE_TO_GROUP, dataset_name=t)
            reps[t] = prep.zscore_samples(res["outlier_filtered"])
        tx = reps["tx"].loc[[i for i in reps["tx"].index if _feature_number(i) >= N_SIGNAL]]
        mx = reps["mx"].loc[[i for i in reps["mx"].index if _feature_number(i) >= N_SIGNAL]]
        return _mean_null_cross_corr(tx, mx, 0)

    normalized = null_corr({"tx": "median_of_ratios", "mx": "pqn"})
    unnormalized = null_corr({"tx": "none", "mx": "none"})
    assert normalized < 0.35
    assert normalized < unnormalized - 0.1
