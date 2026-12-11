"""Explorer bundle: statistics, annotation parsing, enrichment, and end-to-end builds."""
import json
import os

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from tests.explorer_fixtures import make_run, run_info
from tools import annotation_types as annot
from tools import design as dz
from tools import metadata as md
from tools.explorer_bundle import covariation as cv
from tools.explorer_bundle import enrichment as enr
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
    """Set tests and enrichment share the term filters."""
    feats = [f"tx_{i}" for i in range(6)] + [f"mx_{i}" for i in range(4)]
    rows = [(f, "kegg_pathway", "map01100") for f in feats]                 # global map: everything
    rows += [(f, "kegg_pathway", "map00010") for f in ("tx_0", "mx_0")]
    rows += [(f, "kegg_pathway", f"map0003{i}") for i, f in enumerate(("tx_2", "tx_3", "mx_2"))]
    rows += [(f, "metacyc_pathway", "PWY-BIG") for f in feats[:8]]          # 8/9 annotated: too large
    rows += [(f, "metacyc_pathway", "PWY-1") for f in ("tx_1", "mx_1")]
    rows += [("mx_9", "kegg_pathway", "map00020")]                          # not a counting unit
    long_ann = pd.DataFrame(rows, columns=["feature_id", "ann_type", "term_id"]).assign(term_name="")
    settings = enr.enrichment_settings({"max_term_fraction": 0.5})
    usable = build.usable_terms(long_ann, set(feats), settings)
    kept = set(zip(usable["ann_type"], usable["term_id"]))
    assert {("kegg_pathway", "map00010"), ("metacyc_pathway", "PWY-1")} <= kept
    assert not kept & {("kegg_pathway", "map01100"), ("metacyc_pathway", "PWY-BIG"), ("kegg_pathway", "map00020")}
    pairs = build.term_pairs(usable)
    assert {"kegg_pathway::map00010", "metacyc_pathway::PWY-1"} <= set(pairs["entity_id"])
    assert enr.KEGG_GLOBAL_MAP_RE.match("path:map01100") and not enr.KEGG_GLOBAL_MAP_RE.match("rn00010")


def test_metadata_variable_inference():
    meta = pd.DataFrame({"tx": list("abcd"), "mx_hilic_pos": list("efgh"), "organism": ["x", "x", "y", "y"],
                         "group": ["g1", "g1", "g2", "g2"], "replicate": [1, 2, 1, 2], "unique_group": list("ABCD"),
                         "constant": [1, 1, 1, 1]})
    assert md.infer_metadata_variables(meta, ["tx", "mx"]) == ["organism", "group", "replicate"]
    assert md.infer_metadata_variables(meta, ["tx", "mx"], requested=["group"]) == ["group"]
    types = md.infer_variable_types(pd.DataFrame({"t": range(10), "c": list("ab") * 5}), ["t", "c"])
    assert types == {"t": "continuous", "c": "categorical"}


def test_stratified_hypergeometric_matches_enumeration():
    from scipy.stats import hypergeom
    assert np.isclose(enr.stratified_hypergeom_sf(3, [(50, 10, 8)]), hypergeom.sf(2, 50, 10, 8))
    strata = [(30, 6, 5), (20, 8, 4)]
    p1 = hypergeom.pmf(np.arange(6), *strata[0])
    p2 = hypergeom.pmf(np.arange(5), *strata[1])
    joint = np.add.outer(np.arange(6), np.arange(5))
    for k in range(0, 10):
        brute = float((np.outer(p1, p2) * (joint >= k)).sum())
        assert np.isclose(enr.stratified_hypergeom_sf(k, strata), brute), k


def _composition_only(rng):
    """Groups and terms that each hold one data type, with no other relation."""
    feats = [f"tx_{i}" for i in range(200)] + [f"mx_{i}_hilic_pos" for i in range(200)]
    groups = pd.Series([f"g{rng.integers(0, 4)}" if f.startswith("tx") else f"g{rng.integers(4, 8)}"
                        for f in feats], index=feats)
    rows = [(f, "kegg_pathway", f"map{rng.integers(0, 10) + (0 if f.startswith('tx') else 10):05d}", "")
            for f in feats]
    return groups, pd.DataFrame(rows, columns=["feature_id", "ann_type", "term_id", "term_name"])


def test_enrichment_ignores_data_type_composition():
    from scipy.stats import hypergeom
    rng = np.random.default_rng(11)
    groups, long = _composition_only(rng)
    tab, family = enr.enrichment_table(long, groups, ["kegg_pathway"], max_term_fraction=None)
    assert (tab["padj"] > 0.05).mean() > 0.95
    # the unstratified test calls tx terms enriched in tx groups by composition alone
    unstrat = hypergeom.sf(tab["k"] - 1, tab["N"], tab["K"], tab["n"])
    assert (unstrat < 0.05).sum() > 10 * max((tab["p"] < 0.05).sum(), 1)


def test_enrichment_corrects_over_every_possible_pair():
    """200 two-feature terms and 200 two-feature groups, unrelated: a single shared feature (p ~ 0.01)
    is listed for ~400 pairs, but the family is all 40,000 pairs that could share one."""
    rng = np.random.default_rng(12)
    feats = [f"tx_{i}" for i in range(400)]
    groups = pd.Series(np.repeat([f"g{i}" for i in range(200)], 2), index=rng.permutation(feats))
    terms = np.repeat([f"map9{i:04d}" for i in range(200)], 2)
    long = pd.DataFrame({"feature_id": rng.permutation(feats), "ann_type": "kegg_pathway", "term_id": terms,
                         "term_name": ""})
    tab, family = enr.enrichment_table(long, groups, ["kegg_pathway"], max_term_fraction=None)
    assert family == {"kegg_pathway": 200 * 200}
    assert (tab["k"] == 1).sum() > 300 and (tab["padj"] > 0.05).all()
    assert (st.bh_adjust(tab["p"].to_numpy()) < 0.05).sum() > 300    # BH over the listed pairs only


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


def test_between_unit_comparisons_report_units_per_side():
    from tests.test_design import CFG, porphyridium_like
    meta = porphyridium_like()                       # block [treatment, replicate] repeats a factor
    df = pd.DataFrame(np.random.default_rng(15).normal(8, 1, (50, 36)), index=[f"tx_{i}" for i in range(50)],
                      columns=meta.index)
    _, model = _fit(df, meta, CFG)
    lab = {(c.variable, c.label): c for c in model.design.comparisons}
    rep = build.between_unit_replication(model, lab[("treatment", "pH9 vs pH7")])
    assert rep["units"] == [3, 3] and rep["block"] == "treatment+replicate"
    assert build.between_unit_replication(model, lab[("timeofday", "PM vs AM")]) is None   # within each culture


def test_term_spread_is_descriptive_share_in_top_group_beside_random_features():
    groups = pd.Series({"tx_1": "g1", "tx_2": "g1", "mx_3_hilic_pos": "g1", "tx_4": "g2", "tx_5": "noise",
                        "tx_6": "g2", "tx_7": "g2", "tx_8": "g3", "tx_9": "g4"})
    rows = [(f, "kegg_pathway", "map00010", "") for f in ("tx_1", "tx_2", "mx_3_hilic_pos", "tx_4", "tx_5")]
    rows += [(f, "kegg_pathway", "map00020", "") for f in ("tx_6", "tx_7")]
    rows += [(f, "kegg_pathway", "map00030", "") for f in ("tx_8", "tx_9")]
    long = pd.DataFrame(rows, columns=["feature_id", "ann_type", "term_id", "term_name"])
    c = cv.term_spread(long, groups, ["kegg_pathway"], max_term_fraction=None).set_index("term_id")
    assert c.loc["map00010", "top_group"] == "g1" and c.loc["map00010", "n_groups"] == 2
    assert np.isclose(c.loc["map00010", "concentration"], 3 / 4)          # noise members are not counted
    assert c.loc["map00020", "concentration"] == 1.0 and c.loc["map00020", "top_group"] == "g2"
    # random pairs of the 7 grouped tx features (g1 x2, g2 x3, g3, g4) usually fall in two groups
    assert c.loc["map00020", "n_groups_random"] == 2 and c.loc["map00030", "n_groups"] == 2


def test_term_coherence_against_random_sets_of_the_same_kind():
    """A term whose members share a profile co-varies more than random features; a random term does not.
    The random sets come from features with the same annotation type and keep the term's data-type mix."""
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
    out = cv.term_covariation(z, pairs, min_size=3, n_random=400, seed=1).set_index("entity_id")
    assert "kegg_pathway::tiny" not in out.index                            # fewer than min_size features
    c, r = out.loc["kegg_pathway::coherent"], out.loc["kegg_pathway::random"]
    assert c["covaries"] and c["random_percentile"] == 100 and c["coherence"] > 0.5
    assert not r["covaries"] and abs(r["coherence"]) < 0.2
    assert c["coherence_random"] < c["coherence_random_95"] < c["coherence"]
    # the same mean correlation as a data-driven group's coherence
    U = cv.unit_rows(z.loc[coherent].to_numpy())
    r_mat = np.corrcoef(z.loc[coherent].to_numpy())
    assert np.isclose(cv.mean_correlation(U[None])[0], r_mat[np.triu_indices(len(coherent), 1)].mean())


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
    for name in ("samples", "features", "abundance_z", "abundance_log", "annotations_long", "groups", "terms",
                 "enrichment", "associations", "group_eigengenes", "term_eigengenes", "feature_edges", "detection",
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
    for gone in ("agreement", "discovery_votes", "discovery_calibration", "coupling_pairs"):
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
    enr = _pq(out, "enrichment")
    m1 = enr[(enr["ann_type"] == "kegg_module") & (enr["term_id"] == "M00001")].set_index("group")
    assert m1.loc["group_1", "padj"] < 0.05
    rnd = enr[(enr["ann_type"] == "kegg_module") & (enr["term_id"] == "M00099")]
    assert (rnd["padj"] > 0.05).all()
    # knowledge vs data, descriptive: the planted module co-varies and stays together; the random one does not
    terms = _pq(out, "terms").set_index("entity_id")
    assert terms.at["kegg_module::M00001", "covaries"] and not terms.at["kegg_module::M00099", "covaries"]
    assert terms.at["kegg_module::M00001", "n_groups"] < terms.at["kegg_module::M00001", "n_groups_random"]
    m = json.load(open(os.path.join(out, "manifest.json")))
    km = m["term_covariation"]["by_type"]["kegg_module"]
    assert km["n_covary"] >= 1 and km["n_scored"] == int(terms.loc[terms["ann_type"] == "kegg_module",
                                                                     "coherence"].notna().sum())
    assert "top_term" not in _pq(out, "groups").columns                   # groups are never named after a term
    # p-values keep float64 precision (float32 would underflow strong effects to 0)
    assert assoc["p"].dtype == np.float64


def test_bundle_counting_units_and_ms_flags(built):
    method, a, out = built
    feats = _pq(out, "features").set_index("feature_id")
    assert feats.loc["mx_014_hilic_pos", "duplicate_of"] == "mx_013_hilic_pos"
    assert feats.loc["mx_008_hilic_pos", "adduct_of"] == "mx_009_hilic_pos"
    assert "Na" in feats.loc["mx_008_hilic_pos", "adduct_relation"]
    assert feats.loc[feats["dtype"] == "mx", ["mz", "rt"]].notna().all().all()
    # the duplicate is in no set test and no enrichment count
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
    enr = _pq(out, "enrichment")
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
        assert "noise" not in set(enr["group"])                  # noise is never tested as a group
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
    sets = pd.read_parquet(os.path.join(out, "factor_sets.parquet"))
    assert set(sets["entity_type"]) == {"term"}                          # camera for terms only
    fgroups = pd.read_parquet(os.path.join(out, "factor_groups.parquet"))
    assert "p" not in fgroups.columns and "padj" not in fgroups.columns  # groups are described, not tested
    assert fgroups["r"].abs().max() > 0.8                                # planted groups track a factor
    # one scope per set: a set tested jointly for a factor is not also tested per data type
    joint = sets[sets["dtype"] == "joint"].set_index(["factor", "entity_type", "entity_id"]).index
    per = sets[sets["dtype"] != "joint"].set_index(["factor", "entity_type", "entity_id"]).index
    assert not joint.isin(per).any()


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
