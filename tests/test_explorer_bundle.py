"""Explorer bundle: statistics, annotation parsing, term coherence and enrichment, and end-to-end builds."""
import json
import math
import os

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from tests.explorer_fixtures import RAW_EXTRA, make_run, run_info
from tools import annotation_types as annot
from tools import design as dz
from tools import metadata as md
from tools.explorer_bundle import covariation as cv
from tools.explorer_bundle import enrichment as en
from tools.explorer_bundle import knowledge as kn
from tools.explorer_bundle import build
from tools.explorer_bundle import redundancy as rd
from tools.explorer_bundle import stats as st
from tools.explorer_bundle.build import build_explorer_bundle, bundle_is_current
from tools.explorer_bundle.load import DatasetData


# ---- statistics (design + model path used by the bundle) ------------------------------------

def _fit(df: pd.DataFrame, meta: pd.DataFrame, design: dict):
    """Fit ``design`` to log data ``df`` (features x samples) the way the bundle does; returns
    ``{(variable, label): DataFrame(effect, statistic, p, padj)}``."""
    spec = dz.spec_from_config(design, meta)
    data = DatasetData("tx", df, None, "prenormalized")
    model = build.fit_dataset(data, spec, meta)
    out = {}
    for c in model.design.comparisons:
        eff, stat, p = st.contrast_test(model.fit, c.L)
        out[(c.variable, c.label)] = pd.DataFrame({"effect": eff, "statistic": stat, "p": p,
                                                   "padj": st.bh_adjust(p)}, index=df.index)
    return out, model


def _null_design(rng, n_feat=2000, groups=4, reps=5):
    samples = [f"s{i}" for i in range(groups * reps)]
    meta = pd.DataFrame({"trt": np.repeat([f"t{i}" for i in range(groups)], reps)}, index=samples)
    Y = rng.normal(size=(n_feat, len(samples))) * rng.gamma(2, 0.5, size=(n_feat, 1)) + rng.uniform(4, 12, (n_feat, 1))
    return pd.DataFrame(Y, index=[f"tx_f{i}" for i in range(n_feat)], columns=samples), meta


def test_moderated_tests_are_calibrated_under_null():
    df, meta = _null_design(np.random.default_rng(1))
    res, _ = _fit(df, meta, {"factors": ["trt"]})
    for key in (("trt", "omnibus"), ("trt", "t1 vs t0"), ("trt", "t3 vs t2")):
        p = res[key]["p"].to_numpy()
        assert sps.kstest(p, "uniform").pvalue > 0.001, key
        assert abs((p < 0.05).mean() - 0.05) < 0.02, key


def test_planted_effect_detected_and_bh_controls_fdr():
    rng = np.random.default_rng(2)
    df, meta = _null_design(rng)
    sd = df.iloc[:100].std(axis=1).to_numpy()[:, None]
    df.iloc[:100, meta["trt"].to_numpy() == "t0"] += 3 * sd   # a 3-SD shift for each planted feature
    res, _ = _fit(df, meta, {"factors": ["trt"]})
    planted = df.index[:100]
    for key, power in ((("trt", "omnibus"), 0.8), (("trt", "t1 vs t0"), 0.7)):  # 5 vs 5 samples: less power
        hits = res[key]["padj"] < 0.05
        assert hits.loc[planted].mean() > power, key
        assert hits.drop(planted).sum() / max(hits.sum(), 1) < 0.1, key


def _nested(rng, n_feat=3000):
    orgs = [f"o{i}" for i in range(6)]
    samples = [f"{o}-{r}" for o in orgs for r in range(4)]
    meta = pd.DataFrame({"organism": [s.split("-")[0] for s in samples]}, index=samples)
    meta["lineage"] = meta["organism"].map({o: "A" if i < 3 else "B" for i, o in enumerate(orgs)})
    org_eff = rng.normal(0, 1, (n_feat, 6))
    Y = 8 + org_eff[:, [orgs.index(o) for o in meta["organism"]]] + rng.normal(0, 0.5, (n_feat, len(samples)))
    return pd.DataFrame(Y, index=[f"tx_{i}" for i in range(n_feat)], columns=samples), meta


def test_nested_factor_tested_with_block_not_pseudoreplicated():
    df, meta = _nested(np.random.default_rng(3))
    blocked, model = _fit(df, meta, {"factors": ["lineage"], "block": ["organism"]})
    naive, _ = _fit(df, meta, {"factors": ["lineage"]})
    p_block = blocked[("lineage", "B vs A")]["p"]
    p_naive = naive[("lineage", "B vs A")]["p"]
    assert model.rho > 0.5                               # replicates of one organism are correlated
    assert (p_block < 0.05).mean() < 0.08                # calibrated at the organism level
    assert (p_naive < 0.05).mean() > 0.2                 # pseudo-replication inflates


def test_nested_fixed_factor_is_dropped_with_advice():
    df, meta = _nested(np.random.default_rng(3), n_feat=50)
    res, model = _fit(df, meta, {"factors": ["organism", "lineage"]})
    assert model.design.spec.factors == ["organism"]
    assert any("block: [organism]" in n for n in model.design.spec.notes)
    assert not any(k[0] == "lineage" for k in res)


def test_continuous_variable_slope():
    rng = np.random.default_rng(4)
    x = np.tile(np.arange(10, dtype=float), 3)
    meta = pd.DataFrame({"dose": x}, index=[f"s{i}" for i in range(len(x))])
    Y = rng.normal(size=(500, len(x))) + 6
    Y[:50] += 0.5 * x
    res, _ = _fit(pd.DataFrame(Y, index=[f"tx_{i}" for i in range(500)], columns=meta.index), meta,
                  {"factors": ["dose"], "continuous": ["dose"]})
    assert list(res) == [("dose", "slope")]
    tab = res[("dose", "slope")]
    assert (tab.iloc[:50]["padj"] < 0.05).all()
    assert np.allclose(tab.iloc[:50]["effect"].mean(), 0.5, atol=0.1)


def test_pairwise_contrasts_cover_every_pair_with_mean_difference_effects():
    df, meta = _null_design(np.random.default_rng(5), n_feat=200, groups=4)
    res, _ = _fit(df, meta, {"factors": ["trt"]})
    pairs = sorted(lab for v, lab in res if lab != "omnibus")
    assert pairs == ["t1 vs t0", "t2 vs t0", "t2 vs t1", "t3 vs t0", "t3 vs t1", "t3 vs t2"]   # level vs reference
    means = df.T.groupby(meta["trt"]).mean().T
    assert np.allclose(res[("trt", "t3 vs t1")]["effect"], means["t3"] - means["t1"], atol=1e-8)
    # binary variable: one comparison, no F test (it would equal t squared)
    two = meta.assign(trt=np.where(meta["trt"].isin(["t0", "t1"]), "a", "b"))
    res2, _ = _fit(df, two, {"factors": ["trt"]})
    assert list(res2) == [("trt", "b vs a")]


def test_identical_variables_are_tested_once():
    meta = pd.DataFrame({"organism": list("aabbcc"), "lineage": list("XXXXYY"),
                         "group": ["a-X", "a-X", "b-X", "b-X", "c-Y", "c-Y"], "rep": [1, 2] * 3})
    assert md.identical_variables(meta, ["organism", "lineage", "group", "rep"]) == {"group": "organism"}


def test_knn_network_and_layout():
    from tools.explorer_bundle import network as net
    rng = np.random.default_rng(7)
    base = rng.normal(size=(2, 12))
    z = pd.DataFrame(np.vstack([base[0] + rng.normal(0, 0.1, (10, 12)), base[1] + rng.normal(0, 0.1, (10, 12))]),
                     index=[f"tx_a{i}" for i in range(10)] + [f"tx_b{i}" for i in range(10)])
    e = net.knn_edges(z, k=3)
    assert len(e) and not (e["source"] == e["target"]).any()
    same = e["source"].str[3] == e["target"].str[3]
    assert same.mean() > 0.95                                   # neighbours come from the same cluster
    xy = net.layout(z.index, e)
    assert np.isfinite(xy.to_numpy()).all() and len(xy) == 20
    adj = net.adjacency(e)
    assert set(adj.loc[adj["feature_id"] == "tx_a0", "neighbor"]) <= {f"tx_a{i}" for i in range(1, 10)}


def test_bh_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = np.random.default_rng(6).uniform(size=200) ** 3
    assert np.allclose(st.bh_adjust(p), multipletests(p, method="fdr_bh")[1])


# ---- annotations & metadata ---------------------------------------------------------------

def test_annotation_registry_parsing():
    df = pd.DataFrame({
        "feature_id": ["tx_a", "tx_b", "mx_c", "mx_d", "tx_e"],
        "kegg_pathway": ["path:map00010;path:map01100", "Unassigned", "path:map00010", "Unassigned", "Unassigned"],
        "kegg_pathway_name": ["Glycolysis;Metabolic pathways", "Unassigned", "Glycolysis", "Unassigned", "Unassigned"],
        "metacyc_pathway": ["PWY-1;PWY-2", "Unassigned", "PWY-1", "Unassigned", "Unassigned"],
        "metacyc_pathway_name": ["pathway one;pathway two", "Unassigned", "pathway one", "Unassigned", "Unassigned"],
        "tx_modelseed_rxn": ["rxn1;rxn2", "rxn1", "Unassigned", "Unassigned", "rxn2"],
        "tx_pathway": ["Glycolysis", "Glycolysis", "Unassigned", "Unassigned", "Glycolysis"],
        "tx_KEGG_BRITE_ACC": ["ko001;;ko002", "ko001", "Unassigned", "Unassigned", "ko001"],
        "tx_KEGG_BRITE": ["Photo>>>A>>>B;;Chaperones>>>C", "Photo>>>D", "Unassigned", "Unassigned", "Photo>>>E"],
        "tx_AAI_avg": ["0.9", "0.8", "Unassigned", "Unassigned", "0.7"],
        "mx_superclass": ["Unassigned", "Unassigned", "Lipids", "Lipids", "Unassigned"],
        "mx_smiles": ["Unassigned", "Unassigned", "CCO", "CCC", "Unassigned"],
    })
    types = {a.key: a for a in annot.detect_annotation_types(df, ["tx", "mx"])}
    # tx_modelseed_rxn and tx_pathway duplicate the cross-omic layers and are not term types
    assert set(types) == {"kegg_pathway", "metacyc_pathway", "tx_KEGG_BRITE", "mx_superclass"}
    long = annot.explode_all(df, list(types.values()))
    kp = long[long["ann_type"] == "kegg_pathway"]
    assert set(kp["term_id"]) == {"map00010", "map01100"}           # 'path:' prefix stripped
    mc = long[long["ann_type"] == "metacyc_pathway"].set_index(["feature_id", "term_id"])["term_name"]
    assert mc[("tx_a", "PWY-2")] == "pathway two" and mc[("mx_c", "PWY-1")] == "pathway one"
    br = long[long["ann_type"] == "tx_KEGG_BRITE"].set_index(["feature_id", "term_id"])["term_name"]
    assert br[("tx_a", "ko001")] == "Photo" and br[("tx_a", "ko002")] == "Chaperones"


def test_usable_terms_drop_global_maps_and_oversized_terms_for_every_consumer():
    """Set tests, coherence and the per-group counts share the term filters."""
    feats = [f"tx_{i}" for i in range(6)] + [f"mx_{i}" for i in range(4)]
    rows = [(f, "kegg_pathway", "map01100") for f in feats]                 # global map: everything
    rows += [(f, "kegg_pathway", "map00010") for f in ("tx_0", "mx_0")]
    rows += [(f, "kegg_pathway", f"map0003{i}") for i, f in enumerate(("tx_2", "tx_3", "mx_2"))]
    rows += [(f, "metacyc_pathway", "PWY-BIG") for f in feats[:8]]          # 8/9 annotated: too large
    rows += [(f, "metacyc_pathway", "PWY-1") for f in ("tx_1", "mx_1")]
    rows += [("mx_9", "kegg_pathway", "map00020")]                          # not a counting unit
    long_ann = pd.DataFrame(rows, columns=["feature_id", "ann_type", "term_id"]).assign(term_name="")
    settings = kn.term_filter_settings({"max_term_fraction": 0.5})
    usable = kn.usable_terms(long_ann, set(feats), settings)
    kept = set(zip(usable["ann_type"], usable["term_id"]))
    assert {("kegg_pathway", "map00010"), ("metacyc_pathway", "PWY-1")} <= kept
    assert not kept & {("kegg_pathway", "map01100"), ("metacyc_pathway", "PWY-BIG"), ("kegg_pathway", "map00020")}
    pairs = kn.term_pairs(usable)
    assert {"kegg_pathway::map00010", "metacyc_pathway::PWY-1"} <= set(pairs["entity_id"])
    assert kn.KEGG_GLOBAL_MAP_RE.match("path:map01100") and not kn.KEGG_GLOBAL_MAP_RE.match("rn00010")


def test_term_group_counts_count_features_per_data_group():
    """How many of a term's features each Data Group holds (per data type), beside the term's size; noise
    and ungrouped features count in the size only."""
    usable = pd.DataFrame({"ann_type": "kegg_pathway", "term_id": ["map00010"] * 6 + ["map00020"] * 2,
                           "feature_id": ["tx_1", "tx_2", "mx_3_hilic_pos", "tx_4", "tx_5", "tx_6", "tx_4", "tx_7"]})
    groups = pd.Series({"tx_1": "g1", "tx_2": "g1", "mx_3_hilic_pos": "g1", "tx_4": "g2", "tx_5": "noise",
                        "tx_7": "g2"})                                          # tx_6 is not grouped
    c = kn.term_group_counts(usable, groups).set_index(["term_id", "group"])
    assert c.loc[("map00010", "g1"), ["k", "k_tx", "k_mx", "K"]].tolist() == [3, 2, 1, 6]
    assert c.loc[("map00010", "g2"), "k"] == 1 and c.loc[("map00020", "g2"), ["k", "K"]].tolist() == [2, 2]
    assert "noise" not in set(c.index.get_level_values("group"))


def test_metadata_variable_inference():
    meta = pd.DataFrame({"tx": list("abcd"), "mx_hilic_pos": list("efgh"), "organism": ["x", "x", "y", "y"],
                         "group": ["g1", "g1", "g2", "g2"], "replicate": [1, 2, 1, 2], "unique_group": list("ABCD"),
                         "constant": [1, 1, 1, 1]})
    assert md.infer_metadata_variables(meta, ["tx", "mx"]) == ["organism", "group", "replicate"]
    assert md.infer_metadata_variables(meta, ["tx", "mx"], requested=["group"]) == ["group"]
    types = md.infer_variable_types(pd.DataFrame({"t": range(10), "c": list("ab") * 5}), ["t", "c"])
    assert types == {"t": "continuous", "c": "categorical"}


def test_feature_bh_is_per_data_type():
    """A strong metabolite response must not relax the threshold for transcripts."""
    rng = np.random.default_rng(14)
    samples = [f"s{i}" for i in range(10)]
    meta = pd.DataFrame({"trt": np.repeat(["a", "b"], 5)}, index=samples)
    tx = pd.DataFrame(rng.normal(8, 1, (500, 10)), index=[f"tx_{i}" for i in range(500)], columns=samples)
    mx = pd.DataFrame(rng.normal(8, 1, (500, 10)) + 3 * (meta["trt"] == "b").to_numpy(),
                      index=[f"mx_{i}_hilic_pos" for i in range(500)], columns=samples)
    spec = dz.spec_from_config({"factors": ["trt"]}, meta)
    models = {ds: build.fit_dataset(DatasetData(ds, d, None, "prenormalized"), spec, meta)
              for ds, d in (("tx", tx), ("mx", mx))}

    class Capture:
        tabs = []

        def write(self, df):
            self.tabs.append(df)

    build.feature_tests(models, Capture())
    tab = pd.concat(Capture.tabs)
    t = tab[(tab["dtype"] == "tx") & (tab["contrast"] == "b vs a")]
    np.testing.assert_allclose(t["padj"], st.bh_adjust(t["p"].to_numpy()))
    assert (t["padj"] < 0.05).sum() <= 2


def test_term_coherence_against_random_sets_of_the_same_kind():
    """A term whose members share a profile co-varies more than random features; a random term does not.
    The random sets come from features with the same annotation type and keep the term's data-type mix;
    more are drawn only while too few reach the term."""
    rng = np.random.default_rng(3)
    ids = [f"tx_{i}" for i in range(150)] + [f"mx_{i}_hilic_pos" for i in range(100)]
    z = pd.DataFrame(rng.normal(size=(len(ids), 12)), index=ids)
    shared = rng.normal(size=12)
    coherent = ids[:8] + ids[150:154]                      # 8 tx + 4 mx on one profile
    z.loc[coherent] = shared + rng.normal(0, 0.5, (len(coherent), 12))
    rand = list(rng.choice(ids[20:150], 6, replace=False)) + list(rng.choice(ids[160:], 3, replace=False))
    pairs = pd.DataFrame({"entity_id": ["kegg_pathway::coherent"] * len(coherent) + ["kegg_pathway::random"] * len(rand)
                          + ["kegg_pathway::bg"] * 200 + ["kegg_pathway::tiny"] * 2,
                          "feature_id": coherent + rand + list(rng.choice(ids, 200, replace=False)) + ids[30:32]})
    out = cv.term_covariation(z, pairs, min_size=3, n_random=400, max_random=10_000, seed=1).set_index("entity_id")
    assert "kegg_pathway::tiny" not in out.index                            # fewer than min_size features
    c, r = out.loc["kegg_pathway::coherent"], out.loc["kegg_pathway::random"]
    assert c["coherence_n_random"] == 10_000 and c["coherence_p"] == 1 / 10_001 and c["coherence_padj"] < 0.01
    assert c["coherence"] > 0.5
    assert r["coherence_n_random"] == 400 and r["coherence_p"] > 0.05 and r["coherence_padj"] > 0.05
    assert abs(r["coherence"]) < 0.2
    assert c["coherence_random"] < c["coherence_random_95"] < c["coherence"]
    # the same mean correlation as a data-driven group's coherence
    U = cv.unit_rows(z.loc[coherent].to_numpy())
    r_mat = np.corrcoef(z.loc[coherent].to_numpy())
    assert np.isclose(cv.mean_correlation(U[None])[0], r_mat[np.triu_indices(len(coherent), 1)].mean())


def test_term_coherence_p_values_are_calibrated_without_signal():
    """Without any shared signal, coherence p-values are uniform and BH lets at most a stray one through (on
    such null families a run has any discovery about 5% of the time, as BH allows)."""
    rng = np.random.default_rng(8)
    ids = [f"tx_{i}" for i in range(300)]
    z = pd.DataFrame(rng.normal(size=(len(ids), 12)), index=ids)
    pairs = pd.DataFrame([(f"kegg_pathway::t{t}", f) for t in range(150)
                          for f in rng.choice(ids, 5, replace=False)], columns=["entity_id", "feature_id"])
    out = cv.term_covariation(z, pairs, min_size=3, seed=2)
    assert 0.02 < (out["coherence_p"] < 0.05).mean() < 0.09 and (out["coherence_padj"] <= 0.05).sum() <= 2


def test_random_sets_are_uniform_subsets():
    """Both samplers (redraw for small sets, Floyd's algorithm for large ones) give every subset of the pool
    the same chance, and the summed rows of a random set equal the rows of the drawn set."""
    rng = np.random.default_rng(4)
    for P, k in [(9, 2), (6, 3), (8, 6)]:                  # k * k <= P redraws; the others use Floyd
        draws = np.sort(cv._sample(rng, np.arange(P), k, 60_000), axis=1)
        assert (np.diff(draws, axis=1) > 0).all()          # no repeats within a set
        subsets, counts = np.unique(draws, axis=0, return_counts=True)
        assert len(subsets) == math.comb(P, k) and sps.chisquare(counts).pvalue > 0.001
    U = cv.unit_rows(rng.normal(size=(40, 6))).astype(np.float32)
    pool = np.arange(5, 35)
    for k in (3, 12):
        sums = cv._random_sums(U, np.random.default_rng(9), pool, k, 500)
        assert np.allclose(sums, U[cv._sample(np.random.default_rng(9), pool, k, 500)].sum(axis=1), atol=1e-5)


def test_identical_terms_count_once_and_shares_split_by_size():
    """Terms scored on exactly the same features share a member set: one test, one BH slot, one result."""
    rng = np.random.default_rng(5)
    ids = [f"tx_{i}" for i in range(120)]
    z = pd.DataFrame(rng.normal(size=(len(ids), 12)), index=ids)
    z.loc[ids[:4]] = rng.normal(size=12) + rng.normal(0, 0.3, (4, 12))          # one coherent set of 4
    big = list(rng.choice(ids[10:], 30, replace=False))
    terms = {"R1": ids[:4], "R2": ids[:4], "R3": ids[:4],                         # three identical reactions
             "R4": ids[:3], "R5": big, "R6": ids[50:58]}
    pairs = pd.DataFrame([(f"kegg_reaction::{t}", f) for t, fs in terms.items() for f in fs],
                         columns=["entity_id", "feature_id"])
    out = cv.term_covariation(z, pairs, min_size=3, n_random=200, max_random=2_000, seed=1).set_index("entity_id")
    same = out.loc[["kegg_reaction::R1", "kegg_reaction::R2", "kegg_reaction::R3"]]
    assert (same["member_set"] == "kegg_reaction::R1").all() and (same["n_same_members"] == 3).all()
    assert same["coherence"].nunique() == 1 and same["coherence_padj"].nunique() == 1
    assert same["coherence_padj"].iloc[0] < 0.05
    assert out.at["kegg_reaction::R4", "member_set"] == "kegg_reaction::R4"     # a subset is its own set
    assert out.at["kegg_reaction::R4", "n_same_members"] == 1
    sets = out[out.index == out["member_set"]]                                  # BH over the 4 distinct sets
    np.testing.assert_allclose(sets["coherence_padj"], st.bh_adjust(sets["coherence_p"].to_numpy()))
    assert [cv.size_band(n) for n in (3, 5, 6, 20, 21)] == ["≤5 features"] * 2 + ["6–20 features"] * 2 + \
        [">20 features"]


def _enrichment_data(rng, n_groups=8, per_group=(30, 10)):
    """Grouped features: ``n_groups`` Data Groups of ``per_group`` (tx, mx) features each, plus noise."""
    groups = {}
    for g in range(n_groups):
        for i in range(per_group[0]):
            groups[f"tx_{g}_{i}"] = f"group_{g}"
        for i in range(per_group[1]):
            groups[f"mx_{g}_{i}_hilic_pos"] = f"group_{g}"
    for i in range(20):
        groups[f"tx_n_{i}"] = "noise"
    return pd.Series(groups)


def _terms(rows):
    return pd.DataFrame([(f, at, t, "") for at, t, fs in rows for f in fs],
                        columns=["feature_id", "ann_type", "term_id", "term_name"])


def test_term_enrichment_finds_a_concentrated_term_once_over_all_groups():
    """One test per term over every Data Group: concentrated features find their Data Group; scattered ones do
    not. Noise is not a Data Group, and a term needs min_grouped grouped features."""
    rng = np.random.default_rng(11)
    groups = _enrichment_data(rng)
    ids = groups.index[groups != "noise"]
    conc = [f"tx_3_{i}" for i in range(8)] + [f"mx_3_{i}_hilic_pos" for i in range(3)] + ["tx_5_0", "tx_6_0"]
    scattered = list(rng.choice(ids, 13, replace=False))
    bg = [(f"T{t}", list(rng.choice(ids, 6, replace=False))) for t in range(40)]
    usable = _terms([("kegg_module", "conc", conc), ("kegg_module", "scattered", scattered),
                     ("kegg_module", "noisy", ["tx_n_0", "tx_n_1", "tx_n_2", "tx_1_0", "tx_2_0"])] +
                    [("kegg_module", t, fs) for t, fs in bg])
    out = en.term_enrichment(usable, groups, min_grouped=3, seed=1).set_index("entity_id")
    assert list(out.reset_index().columns) == en.ENRICHMENT_COLUMNS
    c = out.loc["kegg_module::conc"]
    assert c["enrichment_group"] == "group_3" and c["enrichment_k"] == 11 and c["enrichment_n"] == 13
    assert c["enrichment_p"] < 1e-3 and c["enrichment_padj"] < 0.01
    assert out.at["kegg_module::scattered", "enrichment_padj"] > 0.05
    assert "kegg_module::noisy" not in out.index               # 2 grouped features: noise does not count


def test_stratified_tails_match_brute_force_and_respect_data_types():
    """The per-Data-Group score is P(sum of per-type hypergeometric draws >= k), and a Data Group made mostly of
    one data type does not look enriched for a term of that type."""
    N, n_gs = {"mx": 20, "tx": 30}, {"mx": np.array([15, 5]), "tx": np.array([5, 25])}
    comp = (("mx", 3), ("tx", 2))
    T = en.stratified_tails(N, n_gs, comp)
    rng = np.random.default_rng(2)
    draws = (rng.hypergeometric(15, 5, 3, 200_000) + rng.hypergeometric(5, 25, 2, 200_000))
    for k in range(6):
        assert abs(T[0, k] - (draws >= k).mean()) < 0.005
    assert np.isclose(T[0, 0], 1.0) and T.shape == (2, 6)
    # 3 mx features in an mx-rich group are about what chance gives; the same 3 in tx-rich group_1 are not
    mx_rich = en.stratified_tails(N, n_gs, (("mx", 3),))
    assert mx_rich[0, 3] > 0.3 and mx_rich[1, 3] < 0.01


def test_term_enrichment_ignores_lone_features_in_small_groups():
    """A Data Group with one of a term's features scores 1, so a lone feature in a small Data Group (P(X >= 1)
    near zero) no longer beats real concentration: 3 of 3 in a Data Group holding half the pool gets p near
    P(all 3 there) = 0.12, not near 1. A term with no two features in one Data Group gets p = 1, and its best
    Data Group is one holding a feature."""
    big = [f"tx_big_{i}" for i in range(50)]
    lone = [f"tx_lone_{i:02d}" for i in range(50)]
    groups = pd.Series({**{f: "big" for f in big}, **{f: f"g{i:02d}" for i, f in enumerate(lone)}})
    rows = [("kegg_module", "conc", big[:3]), ("kegg_module", "spread", [lone[5], lone[10], lone[20]])]
    rows += [("kegg_module", f"bg_{f}", [f]) for f in big + lone]       # pool members, too small to test
    out = en.term_enrichment(_terms(rows), groups, min_grouped=3, seed=5).set_index("entity_id")
    c = out.loc["kegg_module::conc"]
    assert c["enrichment_group"] == "big" and c["enrichment_k"] == 3
    assert 0.08 < c["enrichment_p"] < 0.17
    s = out.loc["kegg_module::spread"]
    assert s["enrichment_p"] == 1.0 and s["enrichment_k"] == 1 and s["enrichment_group"] == "g05"
    assert len(out) == 2
    T = en.concentration_scores({"tx": 100}, {"tx": np.array([50, 1])}, (("tx", 3),))
    assert (T[:, :2] == 1.0).all() and np.isclose(T[0, 3], 50 * 49 * 48 / (100 * 99 * 98))


def test_term_enrichment_pools_bh_across_types_and_merges_identical_sets():
    """Terms with identical grouped features, in any annotation type, are one test (counted under the first by
    annotation type, then ID); BH runs once over the distinct sets of every type."""
    rng = np.random.default_rng(12)
    groups = _enrichment_data(rng)
    ids = groups.index[groups != "noise"]
    conc = [f"tx_2_{i}" for i in range(6)]
    rows = [("kegg_module", "M1", conc), ("kegg_reaction", "R1", conc), ("kegg_reaction", "R2", conc + ["tx_n_0"]),
            ("ec", "E1", conc[:5])]
    rows += [(at, f"T{t}", list(rng.choice(ids, 5, replace=False))) for at in ("ec", "kegg_module") for t in range(15)]
    out = en.term_enrichment(_terms(rows), groups, min_grouped=3, seed=3).set_index("entity_id")
    same = out.loc[["kegg_module::M1", "kegg_reaction::R1", "kegg_reaction::R2"]]    # noise member ignored
    assert (same["enrichment_set"] == "kegg_module::M1").all() and (same["enrichment_n_same"] == 3).all()
    assert same["enrichment_p"].nunique() == 1 and same["enrichment_padj"].nunique() == 1
    assert out.at["ec::E1", "enrichment_set"] == "ec::E1"                          # a subset is its own test
    tested = out[out.index == out["enrichment_set"]]
    assert len(tested) == 1 + 1 + 30
    np.testing.assert_allclose(tested["enrichment_padj"], st.bh_adjust(tested["enrichment_p"].to_numpy()))


def test_term_enrichment_p_values_are_calibrated_without_signal():
    """With Data Group labels unrelated to the terms, the min-p over Data Groups is valid: at every level a no
    larger share of p-values falls below it (the statistic is discrete, so p-values bunch above, not below), and
    BH lets at most a stray one through."""
    rng = np.random.default_rng(13)
    groups = _enrichment_data(rng, n_groups=12, per_group=(20, 8))
    ids = groups.index[groups != "noise"]
    rows = [("kegg_pathway", f"T{t}", list(rng.choice(ids, int(rng.integers(3, 12)), replace=False)))
            for t in range(300)]
    out = en.term_enrichment(_terms(rows), groups, min_grouped=3, seed=4)
    out = out[out["entity_id"] == out["enrichment_set"]]
    assert 0.02 < (out["enrichment_p"] < 0.05).mean() < 0.09 and (out["enrichment_padj"] <= 0.05).sum() <= 2
    for level in (0.01, 0.05, 0.1, 0.2):
        assert (out["enrichment_p"] <= level).mean() < level + 3 * math.sqrt(level * (1 - level) / len(out))


def test_compound_units_keep_best_library_match():
    ids = ["mx_1_hilic_pos", "mx_2_c18_neg", "mx_3_hilic_neg", "mx_4_hilic_pos", "tx_a"]
    key = pd.Series(["KEYA", "KEYA", "KEYA", "", ""], index=ids)
    score = pd.Series([0.8, 0.9, 0.9, np.nan, np.nan], index=ids)
    abund = pd.Series([10, 5, 7, 3, 2], index=ids, dtype=float)
    u = rd.compound_units(ids, key, score, abund).set_index("feature_id")
    assert u.loc["mx_3_hilic_neg", "representative"]          # best score, tie broken by abundance
    assert u.loc[["mx_1_hilic_pos", "mx_2_c18_neg"], "duplicate_of"].eq("mx_3_hilic_neg").all()
    assert u.loc[["mx_4_hilic_pos", "tx_a"], "representative"].all()


def test_adduct_flags_need_mass_rt_and_correlation():
    rng = np.random.default_rng(12)
    base = rng.normal(size=12)
    ids = ["mx_1_hilic_pos", "mx_2_hilic_pos", "mx_3_hilic_pos", "mx_4_hilic_pos", "mx_5_hilic_neg"]
    log = pd.DataFrame([base, base + rng.normal(0, 0.05, 12), base + rng.normal(0, 0.05, 12),
                        rng.normal(size=12), base], index=ids)
    mz = pd.Series([200.0, 200.0 + 21.981943, 201.003355, 200.0 + 21.981943, 200.0 + 21.981943], index=ids)
    rt = pd.Series([5.0, 5.03, 5.01, 5.02, 5.0], index=ids)
    flags = rd.adduct_flags(mz, rt, log).set_index("feature_id")
    assert flags.loc["mx_2_hilic_pos", "adduct_of"] == "mx_1_hilic_pos"
    assert "Na" in flags.loc["mx_2_hilic_pos", "adduct_relation"]
    assert flags.loc["mx_3_hilic_pos", "adduct_relation"] == "13C isotope"
    assert "mx_4_hilic_pos" not in flags.index                # same m/z offset but uncorrelated
    assert "mx_5_hilic_neg" not in flags.index                # other polarity block


# ---- end-to-end builds ----------------------------------------------------------------------

@pytest.fixture(scope="module", params=["hierarchical_clustering", "network_modules", "hdbscan"])
def built(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(request.param)
    a = make_run(str(root), request.param)
    out = build_explorer_bundle(a, run_info=run_info(request.param), force=True)
    return request.param, a, out


def _pq(out, name):
    return pd.read_parquet(os.path.join(out, f"{name}.parquet"))


def test_bundle_files_and_no_unnamed_columns(built):
    method, a, out = built
    m = json.load(open(os.path.join(out, "manifest.json")))
    assert m["grouping_method"] == method and m["schema_version"] == 9
    feats = _pq(out, "features")
    integrated = feats["feature_id"].str.split("_").str[0].value_counts()
    assert m["n_raw_features"] == {ds: int(integrated[ds]) + RAW_EXTRA[ds] for ds in ("tx", "mx")}
    for name in ("samples", "features", "abundance_z", "abundance_log", "annotations_long", "groups", "terms",
                 "term_groups", "associations", "group_eigengenes", "term_eigengenes", "feature_edges", "detection",
                 "context_edges", "gene_coords"):
        df = _pq(out, name)
        assert not any(str(c).startswith("Unnamed") for c in df.columns), name
    assert bundle_is_current(a)
    assert not bundle_is_current(a, {"factors": ["organism"]})   # another design: rebuild
    # automatic design: lineage is nested in organism, group duplicates organism, replicate is an ID
    assert m["design"]["source"] == "auto" and m["design"]["factors"] == ["organism"]
    assert any("block" in n for n in m["design"]["notes"])
    assert m["variables"] == ["organism"]
    assert set(m["models"]) == {"tx", "mx"} and m["models"]["tx"]["method"] == "limma-trend"
    assert m["set_tests"]["joint"] is True and m["set_tests"]["tests"] == {"group": "fry", "term": "camera"}
    for gone in ("agreement", "discovery_votes", "discovery_calibration", "coupling_pairs", "enrichment"):
        assert not os.path.exists(os.path.join(out, f"{gone}.parquet")), gone
    assert "coupling" not in m
    assert m["counting_units"] == {"n_compound_duplicates": 1, "n_adduct_flags": 1}


def test_bundle_recovers_planted_signals(built):
    method, a, out = built
    assoc = _pq(out, "associations")
    org = assoc[assoc["variable"] == "organism"]
    feats_t = org[(org["entity_type"] == "feature") & (org["test"] == "moderated t")]
    assert len(set(feats_t["contrast"])) == 15
    feat = org[(org["entity_type"] == "feature") & (org["contrast"] == "omnibus")].set_index("entity_id")
    planted = [f for f in feat.index if f.startswith("tx_g0") or f.startswith("mx_0")]
    assert (feat.loc[planted, "padj"] < 0.05).mean() > 0.9
    sets = org[org["contrast"] == "o1 vs o0"]
    grp = sets[(sets["entity_type"] == "group") & (sets["test"] == "fry")].set_index(["entity_id", "dtype"])
    assert grp.loc[("group_1", "joint"), "padj"] < 0.05 and grp.loc[("group_1", "joint"), "effect"] < -2   # up in o0
    term = sets[(sets["entity_type"] == "term") & (sets["entity_id"] == "kegg_module::M00001")].set_index("dtype")
    assert list(term.index) == ["joint"]                          # spans tx and mx: one joint test only
    assert term.loc["joint", "padj"] < 0.05                       # responds more than other features
    rnd = sets[(sets["entity_type"] == "term") & (sets["entity_id"] == "kegg_module::M00099")]
    assert (rnd["padj"] > 0.05).all()
    # one test per set: camera for terms, fry for groups, one scope per set
    assert set(sets.loc[sets["entity_type"] == "term", "test"]) == {"camera"}
    assert set(sets.loc[sets["entity_type"] == "group", "test"]) == {"fry"}
    st_rows = sets[sets["entity_type"].isin(["group", "term"])]
    joint_ids = st_rows.loc[st_rows["dtype"] == "joint", "entity_id"]
    assert len(joint_ids) and not joint_ids.isin(st_rows.loc[st_rows["dtype"] != "joint", "entity_id"]).any()
    # knowledge vs data: the planted module co-varies (coherence test); the random one does not
    terms = _pq(out, "terms").set_index("entity_id")
    assert terms.at["kegg_module::M00001", "coherence_padj"] < 0.05
    assert terms.at["kegg_module::M00099", "coherence_padj"] > 0.05
    assert not {"n_groups", "n_groups_random", "concentration", "top_group"} & set(terms.columns)   # no spread
    # enrichment test: the planted module's grouped features are concentrated in group_1; the random one's are not
    assert terms.at["kegg_module::M00001", "enrichment_group"] == "group_1"
    assert terms.at["kegg_module::M00001", "enrichment_padj"] < 0.05
    assert terms.at["kegg_module::M00099", "enrichment_padj"] > 0.05
    assert not {"p", "padj", "n_random"} & set(terms.columns)       # each test's columns are named after it
    # counts per Data Group, descriptive: group_1 holds most of the planted module
    tg = _pq(out, "term_groups")
    m1 = tg[(tg["ann_type"] == "kegg_module") & (tg["term_id"] == "M00001")].set_index("group")
    assert m1["k"].idxmax() == "group_1" and m1.at["group_1", "k"] >= 10 and (m1["K"] >= m1["k"].sum()).all()
    assert not {"top_term", "n_enriched_terms"} & set(_pq(out, "groups").columns)   # groups never named after a term
    # p-values keep float64 precision (float32 would underflow strong effects to 0)
    assert assoc["p"].dtype == np.float64


def test_bundle_counting_units_and_ms_flags(built):
    method, a, out = built
    feats = _pq(out, "features").set_index("feature_id")
    assert feats.loc["mx_014_hilic_pos", "duplicate_of"] == "mx_013_hilic_pos"
    assert feats.loc["mx_008_hilic_pos", "adduct_of"] == "mx_009_hilic_pos"
    assert "Na" in feats.loc["mx_008_hilic_pos", "adduct_relation"]
    assert feats.loc[feats["dtype"] == "mx", ["mz", "rt"]].notna().all().all()
    # the duplicate is in no set test and no Knowledge Group count
    assoc = _pq(out, "associations")
    g = feats.loc["mx_014_hilic_pos", "group"]
    n_mx = assoc[(assoc["entity_type"] == "group") & (assoc["entity_id"] == g) & (assoc["dtype"] == "mx")]["n"]
    members = feats[(feats["group"] == g) & (feats["dtype"] == "mx") & (feats["duplicate_of"] == "")]
    assert n_mx.empty or (n_mx == len(members)).all()
    # integrated but not selected for grouping: a feature row and test results, no group or network position
    extra = feats.loc["tx_extra0"]
    assert not extra["is_selected"] and pd.isna(extra["group"]) and pd.isna(extra["x"]) and extra["is_annotated"]
    assert (assoc["entity_id"] == "tx_extra0").any()
    assert not {"is_integrated", "is_tested"} & set(feats.columns)     # every feature is integrated and tested
    assert set(feats.index) == set(_pq(out, "abundance_log")["feature_id"]) == set(_pq(out, "abundance_z")["feature_id"])
    det = _pq(out, "detection")
    assert set(det["condition"]) <= set(_pq(out, "sample_metadata")["condition"])


def test_bundle_network_and_method_specific_structure(built):
    method, a, out = built
    m = json.load(open(os.path.join(out, "manifest.json")))
    native = json.load(open(os.path.join(out, "native_structure.json")))
    groups = _pq(out, "groups").set_index("group")
    feats = _pq(out, "features").set_index("feature_id")
    tg = _pq(out, "term_groups")
    grouped = feats.dropna(subset=["group"])
    assert grouped[["x", "y"]].notna().all().all()               # every grouped feature is placed
    assert feats.loc[feats["group"].isna(), "x"].isna().all()
    e = _pq(out, "feature_edges")
    pairs = {tuple(sorted(p)) for p in zip(e["source"], e["target"])}
    assert len(pairs) == len(e)                                  # undirected, no duplicates
    if method == "network_modules":
        assert m["network"]["kind"] == "real" and native is None
    else:
        assert m["network"]["kind"] == "knn" and len(e) >= len(grouped)
    if method == "hierarchical_clustering":
        assert native["kind"] == "dendrogram" and native["approximate"] is False
        assert sorted(native["leaf_groups"]) == sorted(groups.index)  # every group cut from the tree: one leaf
        assert dict(zip(native["leaf_groups"], native["leaf_sizes"])) == grouped["group"].value_counts().to_dict()
    if method == "hdbscan":
        assert groups.loc["noise", "is_noise"]
        assert "noise" not in set(tg["group"])                   # noise is never counted as a Data Group
        assert int(m["n_noise"]) == 25


def test_group_dendrogram_draws_one_leaf_per_branch():
    from scipy.cluster.hierarchy import fcluster, linkage
    from tools.explorer_bundle import structure
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(c, 0.3, (10, 4)) for c in (0, 3, 6, 9)])
    ids = pd.Series([f"f{i}" for i in range(len(X))])
    Z = linkage(X, method="average")
    cut = fcluster(Z, t=4, criterion="maxclust")
    groups = pd.Series([f"g{c}" for c in cut], index=ids)
    tree = structure.group_dendrogram(Z, ids, groups)
    assert sorted(tree["leaf_groups"]) == sorted(set(groups))     # a group cut from the tree is one branch
    assert dict(zip(tree["leaf_groups"], tree["leaf_sizes"])) == groups.value_counts().to_dict()
    assert len(tree["icoord"]) == 3                               # the merges above the four branches
    assert structure.group_dendrogram(Z, ids, pd.Series("g1", index=ids)) is None   # one group: nothing to draw
    # unassigned features are not drawn: a whole grey cluster drops out, grey members do not split a branch
    grey = groups.copy()
    grey[grey == groups.iloc[-1]] = "grey"
    grey.iloc[:2] = "grey"
    tree = structure.group_dendrogram(Z, ids, grey)
    assert sorted(tree["leaf_groups"]) == sorted(set(grey) - {"grey"}) and tree["n_unassigned"] == 12
    assert dict(zip(tree["leaf_groups"], tree["leaf_sizes"])) == grey[grey != "grey"].value_counts().to_dict()


def test_leiden_knn_bundle_draws_the_graph_it_grouped_on(tmp_path):
    from explorer.data import Bundle
    from explorer.pages import groups as groups_page
    from explorer.pages import methods as methods_page
    a = make_run(str(tmp_path), "leiden_knn")
    out = build_explorer_bundle(a, run_info=run_info("leiden_knn"), force=True)
    m = json.load(open(os.path.join(out, "manifest.json")))
    assert m["network"]["kind"] == "real" and m["native_structure"] is None
    run_edges = pd.read_csv(os.path.join(a, "feature_network_edge_table.csv"))
    e = _pq(out, "feature_edges")
    assert ({frozenset(p) for p in zip(e["source"], e["target"])}
            == {frozenset(p) for p in zip(run_edges["source"], run_edges["target"])})
    b = Bundle(out)
    assert (b.network_name, b.edge_weight_label) == ("cosine-similarity nearest-neighbour graph", "cosine")
    assert "The run's own cosine-similarity nearest-neighbour graph" in groups_page._network_caption(b)
    assert "correlation network" not in groups_page._network_caption(b)
    assert "is the cosine-similarity nearest-neighbour graph used for grouping" in methods_page._run_paragraph(b)


def test_wgcna_bundle_shows_its_tree_with_merged_modules_on_each_branch(tmp_path):
    from explorer import figures as fg
    from explorer.data import Bundle
    from explorer.pages import groups as groups_page
    a = make_run(str(tmp_path), "wgcna")
    out = build_explorer_bundle(a, run_info=run_info("wgcna"), force=True)
    m = json.load(open(os.path.join(out, "manifest.json")))
    native = json.load(open(os.path.join(out, "native_structure.json")))
    saved = json.load(open(os.path.join(a, "grouping_structure", "wgcna_linkage.json")))
    assert m["network"]["kind"] == "knn" and m["native_structure"] == "dendrogram"
    assert native["label"] == "Clustering tree (WGCNA dendrogram)" and native["approximate"] is False
    assert native["cut_height"] == saved["height_cutoff"] and "merged" in native["note"]
    nodes = pd.read_csv(os.path.join(a, "feature_network_node_table.csv"))
    leaves = pd.Series(native["leaf_sizes"], index=native["leaf_groups"])
    modules = nodes.loc[nodes["group"] != "grey", "group"]
    assert leaves.groupby(level=0).sum().to_dict() == modules.value_counts().to_dict()  # each feature once
    assert (leaves.index == "module_1").sum() == 2                # merged after the cut: one leaf per branch
    n_grey = int((nodes["group"] == "grey").sum())
    assert n_grey and "grey" not in leaves.index and f"The {n_grey} unassigned features are not drawn" in native["note"]
    b = Bundle(out)
    assert "Clustering tree (WGCNA dendrogram)" in str(groups_page.layout(b, {}))
    assert "(see 'Clustering tree')" in groups_page._network_caption(b)
    hover = fg.dendrogram(native, "light").data[1].text
    assert any(t.startswith("module_1 · ") and t.endswith(" features") for t in hover)


def test_bundle_rebuild_skipped_when_current(built, caplog):
    method, a, out = built
    before = os.path.getmtime(os.path.join(out, "manifest.json"))
    build_explorer_bundle(a, run_info=run_info(method))
    assert os.path.getmtime(os.path.join(out, "manifest.json")) == before


def test_bundle_latent_factors(tmp_path):
    a = make_run(str(tmp_path), "network_modules", latent_factors=True)
    design = {"factors": ["lineage"], "block": ["organism"]}
    out = build_explorer_bundle(a, design_config=design, run_info=run_info("network_modules"), force=True)
    m = json.load(open(os.path.join(out, "manifest.json")))
    lf = m["latent_factors"]
    assert lf["available"] and lf["tests"]["unit"] == "organism" and lf["tests"]["df_between"] == 4
    assert {f["factor_class"] for f in lf["factors"]} <= {"shared", "tx-specific", "mx-specific"}
    import duckdb
    fa = duckdb.sql(f"select * from '{out}/associations.parquet' where entity_type = 'factor'").df()
    assert set(fa["test"]) == {"GLS t"} and set(fa["entity_id"]) == {f["factor"] for f in lf["factors"]}
    weights = pd.read_parquet(os.path.join(out, "factor_weights.parquet"))
    assert set(weights["dtype"]) == {"tx", "mx"} and (weights.groupby(["dtype", "factor"])["rank"].min() == 1).all()
    for gone in ("factor_sets", "factor_groups"):                    # no Knowledge or Data Group tests on factors
        assert not os.path.exists(os.path.join(out, f"{gone}.parquet")), gone
    assert all("n_terms_significant" not in f for f in lf["factors"])


def test_bundle_without_latent_factors_and_staleness(tmp_path):
    a = make_run(str(tmp_path), "network_modules")
    out = build_explorer_bundle(a, run_info=run_info("network_modules"), force=True)
    m = json.load(open(os.path.join(out, "manifest.json")))
    assert m["latent_factors"] == {"available": False}
    assert not os.path.exists(os.path.join(out, "factors.parquet"))
    assert bundle_is_current(a)
    from tools import latent_factors as lfs
    proc = os.path.dirname(a)
    lfs.run_stage(a, {"tx": os.path.join(proc, "transcriptomics"), "mx": os.path.join(proc, "metabolomics")},
                  "paired", {"n_restarts": 1, "n_factors": 4})
    assert not bundle_is_current(a)                         # new stage outputs make the bundle stale
    pd.DataFrame({"x": [1]}).to_parquet(os.path.join(out, "agreement.parquet"))     # a table of an older schema
    build_explorer_bundle(a, run_info=run_info("network_modules"), force=True)
    assert not os.path.exists(os.path.join(out, "agreement.parquet"))
    assert os.path.exists(os.path.join(out, "factors.parquet")) and bundle_is_current(a)


def test_bundle_refuses_mismatched_integrated_and_tested_features(tmp_path):
    """The tests read outlier_filtered_data.csv, the integration was built from it: a stale mix is refused."""
    a = make_run(str(tmp_path), "network_modules")
    path = os.path.join(os.path.dirname(a), "transcriptomics", "outlier_filtered_data.csv")
    df = pd.read_csv(path, index_col=0)
    df.iloc[1:].to_csv(path)
    with pytest.raises(ValueError, match="different features"):
        build_explorer_bundle(a, run_info=run_info("network_modules"), force=True)


def test_bundle_refuses_a_run_without_raw_data(tmp_path):
    a = make_run(str(tmp_path), "network_modules")
    os.remove(os.path.join(os.path.dirname(a), "metabolomics", "raw_data.csv"))
    with pytest.raises(FileNotFoundError, match="raw_data.csv"):
        build_explorer_bundle(a, run_info=run_info("network_modules"), force=True)


def test_manifest_and_methods_state_the_outlier_filter(tmp_path):
    from types import SimpleNamespace

    from explorer.pages.methods import _outlier_status, _outlier_text
    a = make_run(str(tmp_path), "network_modules")
    cfg = {"tx": {"normalization_parameters": {"outlier_filter": {"method": "grubbs", "params": {"alpha": 0.05}}}},
           "mx": {"normalization_parameters": {"outlier_filter": {"method": "none"}}}}
    out = build_explorer_bundle(a, run_info=run_info("network_modules"), datasets_config=cfg, force=True)
    m = json.load(open(os.path.join(out, "manifest.json")))
    assert m["outlier_filter"] == {"tx": {"method": "grubbs", "alpha": 0.05}, "mx": {"method": "none", "alpha": None}}
    b = SimpleNamespace(manifest=m)
    assert "in tx (not in mx)" in _outlier_text(b) and "α = 0.05" in _outlier_text(b)
    assert "not applied in mx" in _outlier_status(b)
    assert "No replicate outlier filter" in _outlier_text(SimpleNamespace(manifest={"outlier_filter": {
        "tx": {"method": "none", "alpha": None}}}))
    assert _outlier_status(SimpleNamespace(manifest={})) == ""            # settings unknown: no claim


def test_methods_states_which_data_form_each_result_uses():
    from types import SimpleNamespace

    from explorer.pages.methods import _data_forms
    paired = _data_forms(SimpleNamespace(manifest={"replicate_pairing": "paired"}))
    for form in ("**Raw input**", "**log2 abundance**", "**Integrated z-scores**"):
        assert form in paired
    assert "**every test**" in paired and "**Never tested.**" in paired
    assert "SD 1 across samples" in paired and "condition medians" not in paired
    unpaired = _data_forms(SimpleNamespace(manifest={"replicate_pairing": "unpaired"}))
    assert "across the condition medians" in unpaired and "no replicates left to test" in unpaired


# ---- context (display only): molecular families and genome neighbourhoods ------------------------

def test_bundle_context_tables(built):
    method, a, out = built
    m = json.load(open(os.path.join(out, "manifest.json")))
    assert m["context"]["molecular"] == {"n_edges": 3, "n_features": 5, "n_families": 2}
    assert m["context"]["genomic"]["window"] == 10 and m["context"]["genomic"]["n_pairs"] == 7
    ce = _pq(out, "context_edges")
    mol = ce[ce["kind"] == "molecular"].set_index(["source", "target"])
    assert set(mol.index) == {("mx_003_hilic_pos", "mx_203_hilic_pos"), ("mx_203_hilic_pos", "mx_204_hilic_pos"),
                              ("mx_103_hilic_pos", "mx_104_hilic_pos")}       # mx_999 is not in the data
    assert mol.loc[("mx_203_hilic_pos", "mx_204_hilic_pos"), "cosine"] == pytest.approx(0.85)
    gen = ce[ce["kind"] == "genomic"].set_index(["source", "target"])
    assert gen.loc[("tx_extra1", "tx_g0f0"), "gene_distance"] == 4           # counted over every GFF gene
    assert gen.loc[("tx_extra1", "tx_g0f2"), "gene_distance"] == 2
    assert gen.loc[("tx_extra1", "tx_g0f2"), "bp_gap"] == 2000 - 800 - 1
    assert not any("tx_extra2" in k for k in gen.index)                       # 23 genes away
    assert ("tx_extra3", "tx_g1f0") in gen.index
    f = _pq(out, "features").set_index("feature_id")
    assert f.loc["mx_003_hilic_pos", "mol_family"] == f.loc["mx_204_hilic_pos", "mol_family"] == "MF1"
    assert f.loc["mx_103_hilic_pos", "mol_family"] == "MF2" and f["mol_family"].notna().sum() == 5
    assert f.loc["tx_g0f0", "locus"] == "chr1:40,000,000–40,000,800 (-)"
    assert f.loc["tx_extra3", "display_name"] == "ABC transporter permease"  # GFF product: name, not annotation
    assert not f.loc["tx_extra3", "is_annotated"]
    gc = _pq(out, "gene_coords").set_index("feature_id")
    assert gc["start"].dtype == np.int64 and gc.loc["tx_extra2", "start"] == 40_025_000
    assert gc.loc["tx_orphan_a", "label"] == "orphan_a" and not gc.loc["tx_orphan_a", "in_data"]
    assert gc.loc["tx_extra1", "rank"] == 4 and gc["in_data"].sum() == 7


def test_new_context_file_makes_the_bundle_stale(built):
    method, a, out = built
    proc = os.path.dirname(a)
    assert bundle_is_current(a)
    extra = os.path.join(proc, "transcriptomics", "effective_library_size.csv")
    open(extra, "w").write("sample,effective_library_size\n")
    try:
        assert not bundle_is_current(a)      # a source file appeared after the build
    finally:
        os.remove(extra)
    assert bundle_is_current(a)


def test_context_functions_restrict_to_analysed_features():
    from tools.explorer_bundle import context as cx
    edges = pd.DataFrame({"source": ["a", "b", "c", "x"], "target": ["b", "c", "a", "a"], "cosine": [0.9, 0.8, 0.7, 0.99]})
    e, fam = cx.molecular_context(edges, ["a", "b", "c", "d"])
    assert len(e) == 3 and fam[["a", "b", "c"]].tolist() == ["MF1"] * 3 and pd.isna(fam["d"])
    coords = pd.DataFrame({"feature_id": ["g1", "g2", "g3", "p1", "g4"], "gene_id": ["1", "2", "3", "1", "4"],
                           "seqid": ["s", "s", "s", "s", "t"], "start": [1, 100, 200, 1, 1], "end": [50, 150, 250, 50, 9],
                           "strand": ["+", "+", "-", "+", "+"], "product": None, "name": ["n1", None, None, "n1", None]})
    pos = cx.gene_positions(coords, {"g1", "g3", "p1", "g4"})
    assert pos.set_index("feature_id").loc[["g1", "p1", "g2", "g3"], "rank"].tolist() == [0, 0, 1, 2]
    gen = cx.genomic_context(pos, 1).set_index(["source", "target"])
    assert gen.loc[("g1", "p1"), "gene_distance"] == 0                      # one gene, two data types
    assert ("g1", "g3") not in gen.index and ("g3", "p1") not in gen.index  # two genes apart (g2 between)
    assert len(cx.genomic_context(pos, 2)) == 3
