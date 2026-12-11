"""MX processing methods: the GNPS2 Everything Bagel reader, its extraction-control filter and
library-hit columns, and the method setting.

The standard (JGI MZmine + GNPS2 FBMN) reader is covered by test_annotation_sources.py and
test_integration_metadata.py.
"""
import logging

import numpy as np
import pandas as pd
import pytest

from tools import helpers as hlp
from tools import preprocessing as prep
from tools.explorer_bundle import build

SAMPLES = ["proj_NEG_MSMS_1-d_ctl_1_Run1", "proj_NEG_MSMS_2-d_trt_1_Run2"]
BLANK = "proj_NEG_MSMS_9-d_ExCtrl-1bd_1_Run9"


def _write_eb_quant(root, chrom="C18", pol="NEG", adduct="[M-H]1-"):
    """Five features: 1 and 5 pass; 2 is an M+1 isotope, 3 is below 3x the extraction control,
    4 elutes after the C18 window (0.5-10 min)."""
    d = root / chrom / pol
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "row ID": [1, 2, 3, 4, 5],
        "row m/z": [114.0561, 115.0595, 250.1, 300.2, 179.0561],
        "row retention time": [2.0, 2.0, 3.0, 12.5, 4.0],
        "row ion mobility": [np.nan] * 5,
        "Gaussian_similarity": [0.97, 0.95, 0.9, 0.9, 0.98],
        "isotope": ["M+0", "M+1", "M+0", "M+0", "M+0"],
        "adduct": [adduct] * 5,
        "is_isf": [False] * 5,
        "feature_group": [1, 1, 2, 3, 4],
        f"{SAMPLES[0]}.mzML Peak area": [1000, 100, 50, 5000, 800],
        f"{SAMPLES[1]}.mzML Peak area": [1200, 120, 60, 6000, 0],
        f"{BLANK}.mzML Peak area": [10, 1, 40, 10, 100],
    }).to_csv(d / hlp.EVERYTHING_BAGEL_QUANT_FILE, index=False)
    return d


def _write_eb_library(pol_dir):
    pd.DataFrame({
        "query_idx": [0, 1, 2, 3],
        "query_scan": [1, 1, 5, 3],
        "query_file": ["aligned_features_filled.mgf"] * 4,
        "cosine": [0.92, 0.75, 0.88, 0.95],
        "matched_peaks": [8, 4, 7, 9],
        "NAME": ["L-proline [M-H]-", "proline analog [M-H]-", "glucose [M-H]-", "filtered feature [M-H]-"],
        "PREFERRED_NAME": ["L-proline", "N/A", "", "x"],
        "INCHI": ["InChI=1S/C5H9NO2/proline", "N/A", "InChI=1S/C6H12O6/glucose", "N/A"],
        "INCHIAUX": ["ONIBWKKTOPOVIA-BYPYZUCNSA-N", "N/A", "WQZGKKKJIJFFOK-GASJEMHNSA-N",
                     "AAAAAAAAAAAAAA-UHFFFAOYSA-N"],
        "SMILES": ["OC(=O)C1CCCN1", "N/A", "OCC1OC(O)C(O)C(O)C1O", "N/A"],
        "FORMULA": ["C5H9NO2", "N/A", "C6H12O6", "N/A"],
        "CHEMONT_SUPERCLASS": ["Organic acids and derivatives", "N/A", "Organic oxygen compounds", "N/A"],
        "NPCLASSIFIER_PATHWAY": ["Amino acids and Peptides", "N/A", "Carbohydrates", "N/A"],
        "USI": ["mzspec:GNPS:GNPS-LIBRARY:accession:CCMSLIB1", "mzspec:GNPS:GNPS-LIBRARY:accession:CCMSLIB2",
                "mzspec:GNPS:GNPS-LIBRARY:accession:CCMSLIB3", "mzspec:GNPS:GNPS-LIBRARY:accession:CCMSLIB4"],
    }).to_csv(pol_dir / hlp.EVERYTHING_BAGEL_LIBRARY_FILE, sep="\t", index=False)


MS_COMPOUNDS = pd.DataFrame({
    "id": ["cpd00129", "cpd00027"],
    "inchikey": ["ONIBWKKTOPOVIA-BYPYZUCNSA-N", "WQZGKKKJIJFFOK-GASJEMHNSA-N"],
    "aliases": ["KEGG: C00148", "KEGG: C00031"],
    "is_obsolete": [0, 0],
})


def _eb_annotation(tmp_path, **kw):
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    MS_COMPOUNDS.to_csv(out / "modelseed_compounds.tsv", sep="\t", index=False)
    raw = hlp.get_mx_data(str(tmp_path), str(out), "raw_data.csv", "C18", "NEG", method="everything_bagel")
    ann = hlp.generate_mx_annotation_table(
        raw_data=raw, dataset_raw_dir=str(tmp_path), polarity="NEG", chromatography="C18",
        output_dir=str(out), output_filename="annotation_table.csv", inchikey_col="InChIKey",
        method="everything_bagel", **kw,
    )
    return raw, ann


# ---- quant table ---------------------------------------------------------------------------------

def test_everything_bagel_quant_drops_isotopes_and_applies_jgi_filter(tmp_path):
    _write_eb_quant(tmp_path)
    raw = hlp.get_mx_data(str(tmp_path), str(tmp_path), "raw_data.csv", "C18", "NEG", method="everything_bagel")

    assert raw["CompoundID"].tolist() == ["mx_1", "mx_5"]
    # sample names lose ".mzML Peak area"; QC columns are gone; the extraction control stays until linking
    assert list(raw.columns) == ["CompoundID", *SAMPLES, BLANK]
    assert raw.set_index("CompoundID").loc["mx_1", SAMPLES[1]] == 1200


def test_everything_bagel_ids_and_feature_info_in_multigroup_runs(tmp_path):
    _write_eb_quant(tmp_path, pol="neg")       # polarity folder matched case-insensitively
    info = hlp.get_mx_feature_info(str(tmp_path), ["C18"], ["POS", "NEG"], method="everything_bagel")
    assert info.index.tolist() == ["mx_1_c18_neg", "mx_5_c18_neg"]
    assert info.loc["mx_5_c18_neg", "mz"] == pytest.approx(179.0561)
    assert info.loc["mx_1_c18_neg", "rt"] == pytest.approx(2.0)


def test_everything_bagel_table_in_wrong_polarity_folder_is_rejected(tmp_path):
    _write_eb_quant(tmp_path, pol="POS")        # negative-mode adducts in a POS folder
    with pytest.raises(ValueError, match="POS folder"):
        hlp.get_mx_data(str(tmp_path), str(tmp_path), "raw_data.csv", "C18", "POS", method="everything_bagel")


def test_everything_bagel_files_may_carry_the_gnps2_task_prefix(tmp_path):
    """GNPS2 file downloads are named ``<task id>-<file>``; both namings are read, but only one copy."""
    d = _write_eb_quant(tmp_path)
    task = "d1c73a8ebe2b4ea181a3142a934124eb-"
    (d / hlp.EVERYTHING_BAGEL_QUANT_FILE).rename(d / f"{task}{hlp.EVERYTHING_BAGEL_QUANT_FILE}")
    _write_eb_library(d)
    (d / hlp.EVERYTHING_BAGEL_LIBRARY_FILE).rename(d / f"{task}{hlp.EVERYTHING_BAGEL_LIBRARY_FILE}")
    _write_pairs(d / f"{task}{hlp.EVERYTHING_BAGEL_NETWORK_FILE}", [(1, 5, -65.0, 0.8, 1)])

    raw, ann = _eb_annotation(tmp_path)
    assert {"mx_1", "mx_5"} <= set(raw["CompoundID"]) and "mx_2" not in set(raw["CompoundID"])
    assert ann.loc["mx_1", "Compound_Name"] == "L-proline"
    net = hlp.read_mx_network(str(tmp_path), "C18", "NEG", "everything_bagel", raw["CompoundID"])
    assert net[["source", "target"]].values.tolist() == [["mx_1", "mx_5"]]

    _write_eb_quant(tmp_path)                    # a second, unprefixed copy beside the first
    with pytest.raises(ValueError, match="Several aligned_features.csv"):
        hlp.get_mx_data(str(tmp_path), str(tmp_path), "raw_data.csv", "C18", "NEG", method="everything_bagel")


def test_standard_method_does_not_read_everything_bagel_files(tmp_path):
    _write_eb_quant(tmp_path)
    with pytest.raises(FileNotFoundError):
        hlp.get_mx_data(str(tmp_path), str(tmp_path), "raw_data.csv", "C18", "NEG", method="standard")


# ---- library hits --------------------------------------------------------------------------------

def test_everything_bagel_library_hits_are_annotated_like_fbmn(tmp_path):
    pol_dir = _write_eb_quant(tmp_path)
    _write_eb_library(pol_dir)
    raw, ann = _eb_annotation(tmp_path)

    assert sorted(ann.index) == ["mx_1", "mx_5"]                 # the hit of filtered feature 3 is not used
    # default library filter (cosine >= 0.7, matched peaks >= 6) drops the 4-peak hit of feature 1
    assert ann.loc["mx_1", "Compound_Name"] == "L-proline"
    assert ann.loc["mx_1", "compound_key"] == "ONIBWKKTOPOVIA"
    assert ann.loc["mx_1", "library_score"] == pytest.approx(0.92)
    assert ann.loc["mx_1", "modelseed_id"] == "cpd00129" and ann.loc["mx_1", "kegg_compound"] == "C00148"
    assert ann.loc["mx_1", "superclass"] == "Organic acids and derivatives"
    assert ann.loc["mx_1", "npclassifier_pathway"] == "Amino acids and Peptides"
    assert ann.loc["mx_1", "InChiKey"] == "ONIBWKKTOPOVIA-BYPYZUCNSA-N"
    assert ann.loc["mx_1", "mz"] == pytest.approx(114.0561)
    # blank PREFERRED_NAME: the library NAME is used
    assert ann.loc["mx_5", "Compound_Name"] == "glucose [M-H]-"
    assert ann.loc["mx_5", "compound_key"] == "WQZGKKKJIJFFOK"


def test_everything_bagel_library_filter_uses_cosine_and_matched_peaks(tmp_path):
    pol_dir = _write_eb_quant(tmp_path)
    _write_eb_library(pol_dir)
    _, ann = _eb_annotation(tmp_path, library_filter={"enabled": False})
    # both hits of feature 1 pooled; the N/A preferred name falls back to NAME, N/A structures are dropped
    assert ann.loc["mx_1", "Compound_Name"] == "L-proline;;proline analog [M-H]-"
    assert ann.loc["mx_1", "InChiKey"] == "ONIBWKKTOPOVIA-BYPYZUCNSA-N"

    hits = hlp.read_mx_library_hits(str(tmp_path), "C18", "NEG", method="everything_bagel")
    assert {"#Scan#", "MQScore", "SharedPeaks", "InChIKey", "Compound_Name", "metabolite_id"} <= set(hits.columns)
    assert hits["#Scan#"].tolist() == [1, 1, 5, 3] and hits["metabolite_id"].iloc[0] == "mx_1"
    assert hits["InChIKey"].isna().sum() == 1


def test_missing_everything_bagel_library_leaves_features_unannotated(tmp_path, caplog):
    _write_eb_quant(tmp_path)
    with caplog.at_level(logging.WARNING):
        raw, ann = _eb_annotation(tmp_path)
    assert sorted(ann.index) == ["mx_1", "mx_5"] and (ann["compound_key"] == "").all()
    assert hlp.EVERYTHING_BAGEL_LIBRARY_FILE in caplog.text


def test_malformed_everything_bagel_library_stops_the_run(tmp_path):
    pol_dir = _write_eb_quant(tmp_path)
    pd.DataFrame({"query_scan": [1], "cosine": [0.9]}).to_csv(
        pol_dir / hlp.EVERYTHING_BAGEL_LIBRARY_FILE, sep="\t", index=False)
    with pytest.raises(ValueError, match="missing column"):
        _eb_annotation(tmp_path)


# ---- blank filter --------------------------------------------------------------------------------

def test_blank_filter_mask_matches_jgi_rule():
    quant = pd.DataFrame({
        "s1": [100.0, 30.0, 90.0, 500.0, np.nan],
        "s2": [10.0, 20.0, 0.0, 400.0, 5.0],
        "x_EXCTRL_1": [10.0, 10.0, 30.0, 1.0, 0.0],
        "x_ExCtrl_2": [20.0, 0.0, 0.0, 1.0, 0.0],
    })
    rt = pd.Series([1.0, 5.0, 2.0, 18.0, 3.0])
    settings = hlp.blank_filter_settings(None)
    keep = hlp.blank_filter_mask(quant, rt, "hilic", settings)     # window keys match case-insensitively
    # 1: 100 > 3*20; 2: 30 = 3*10 is not strictly greater; 3: 90 = 3*30 not greater; 4: outside 0.8-17.5
    assert keep.tolist() == [True, False, False, False, True]

    no_rt = hlp.blank_filter_settings({"rt_window": None})
    assert hlp.blank_filter_mask(quant, rt, "HILIC", no_rt).tolist() == [True, False, False, True, True]
    rt_only = hlp.blank_filter_settings({"min_fold": None})
    assert hlp.blank_filter_mask(quant, rt, "HILIC", rt_only).tolist() == [True, True, True, False, True]
    off = hlp.blank_filter_settings({"enabled": False})
    assert hlp.blank_filter_mask(quant, rt, "HILIC", off).all()


def test_blank_filter_without_window_for_chromatography_keeps_all_rts(caplog):
    quant = pd.DataFrame({"s1": [100.0, 100.0], "ExCtrl_1": [1.0, 1.0]})
    rt = pd.Series([0.1, 25.0])
    with caplog.at_level(logging.WARNING):
        keep = hlp.blank_filter_mask(quant, rt, "RP", hlp.blank_filter_settings(None))
    assert keep.all() and "no window for chromatography 'RP'" in caplog.text


def test_blank_filter_needs_extraction_control_columns():
    quant = pd.DataFrame({"s1": [100.0], "s2": [50.0]})
    with pytest.raises(ValueError, match="no sample column contains 'ExCtrl'"):
        hlp.blank_filter_mask(quant, pd.Series([2.0]), "C18", hlp.blank_filter_settings(None))


@pytest.mark.parametrize("bad", [
    {"fold": 3},
    {"enabled": "yes"},
    {"blank_pattern": ""},
    {"min_fold": 0},
    {"min_fold": True},
    {"rt_window": [0.5, 10]},
    {"rt_window": {"C18": [10, 0.5]}},
    {"rt_window": {"C18": [0.5]}},
])
def test_blank_filter_settings_reject_bad_values(bad):
    with pytest.raises(ValueError, match="blank_filter"):
        hlp.blank_filter_settings(bad)


def test_blank_filter_settings_defaults_and_window_override():
    s = hlp.blank_filter_settings(None)
    assert s["min_fold"] == 3 and s["blank_pattern"] == "ExCtrl"
    assert s["rt_window"] == {"hilic": (0.8, 17.5), "c18": (0.5, 10.0)}
    s = hlp.blank_filter_settings({"rt_window": {"C18": [0.5, 20], "HILIC": None}})
    assert s["rt_window"] == {"c18": (0.5, 20.0), "hilic": None}


# ---- method setting ------------------------------------------------------------------------------

def test_mx_method_setting():
    assert prep.mx_method(None) == "standard" and prep.mx_method({}) == "standard"
    assert prep.mx_method({"method": "everything_bagel"}) == "everything_bagel"
    with pytest.raises(ValueError, match="datasets.mx.method"):
        prep.mx_method({"method": "bagel"})
    with pytest.raises(ValueError, match="datasets.mx.method"):
        hlp.get_mx_data("/nonexistent", "", "raw.csv", "C18", "NEG", method="bagel")


def test_bundle_names_the_mx_method():
    cfg = {"mx": {"method": "everything_bagel"}, "tx": {}}
    assert build.mx_input_summary(cfg, ["tx", "mx"]) == {
        "method": "everything_bagel", "name": "GNPS2 Everything Bagel", "quantity": "peak area"}
    assert build.mx_input_summary({"mx": {}}, ["mx"])["quantity"] == "peak height"
    assert build.mx_input_summary(cfg, ["tx"]) is None and build.mx_input_summary(None, ["mx"]) is None


# ---- molecular network and predicted formulas (context, display only) ------------------------------

PAIR_COLUMNS = ["CLUSTERID1", "CLUSTERID2", "DeltaMZ", "Cosine", "ComponentIndex"]


def _write_pairs(path, rows):
    pd.DataFrame(rows, columns=PAIR_COLUMNS).to_csv(path, sep="\t", index=False)


def test_molecular_network_keeps_edges_between_features_of_the_data(tmp_path):
    d = _write_eb_quant(tmp_path)
    # 1-5 twice (both directions, two cosines); 1-2: an isotope; 3-5: a blank-filtered feature
    _write_pairs(d / hlp.EVERYTHING_BAGEL_NETWORK_FILE,
                 [(1, 5, -65.0, 0.80, 1), (5, 1, 65.0, 0.85, 1), (1, 2, -1.0, 0.99, 1), (3, 5, 70.9, 0.9, 1)])
    raw = hlp.get_mx_data(str(tmp_path), str(tmp_path), "raw.csv", "C18", "NEG", method="everything_bagel")
    net = hlp.read_mx_network(str(tmp_path), "C18", "NEG", "everything_bagel", raw["CompoundID"])
    assert net[["source", "target"]].values.tolist() == [["mx_1", "mx_5"]]
    assert net["cosine"].tolist() == [0.85]          # one row per pair, the higher cosine
    assert net.index.name == "edge" and list(net.columns) == list(hlp.MX_NETWORK_COLUMNS)


def test_molecular_network_standard_file_multigroup_ids_and_ambiguity(tmp_path):
    d = tmp_path / "C18"
    d.mkdir()
    _write_pairs(d / "20220727_JGI_C18-Lipid_negative_filtered_pairs.tsv", [(1, 5, -65.0, 0.8, 1)])
    net = hlp.read_mx_network(str(tmp_path), "C18", ["NEG", "POS"], "standard", ["mx_1_c18_neg", "mx_5_c18_neg"])
    assert net[["source", "target"]].values.tolist() == [["mx_1_c18_neg", "mx_5_c18_neg"]]
    _write_pairs(d / "copy_negative_filtered_pairs.tsv", [(1, 5, -65.0, 0.8, 1)])
    with pytest.raises(ValueError, match="Several files"):
        hlp.read_mx_network(str(tmp_path), "C18", "NEG", "standard", ["mx_1", "mx_5"])


def test_no_molecular_network_file_gives_an_empty_table(tmp_path, caplog):
    _write_eb_quant(tmp_path)
    with caplog.at_level(logging.INFO, logger="tools.helpers"):
        net = hlp.read_mx_network(str(tmp_path), "C18", "NEG", "everything_bagel", ["mx_1"])
    assert net.empty and list(net.columns) == list(hlp.MX_NETWORK_COLUMNS)
    assert "No molecular-network file" in caplog.text


def test_malformed_molecular_network_stops_the_run(tmp_path):
    d = _write_eb_quant(tmp_path)
    pd.DataFrame({"node_a": [1], "node_b": [5]}).to_csv(d / hlp.EVERYTHING_BAGEL_NETWORK_FILE, sep="\t", index=False)
    with pytest.raises(ValueError, match="missing column"):
        hlp.read_mx_network(str(tmp_path), "C18", "NEG", "everything_bagel", ["mx_1", "mx_5"])


def test_predicted_formulas_join_the_annotation_table_but_are_never_terms(tmp_path):
    d = _write_eb_quant(tmp_path)
    _write_eb_library(d)
    pd.DataFrame({
        "feature_id": [1, 2, 5, 3],
        "raw_formula": ["C5H9NO2", "C5H9NO2", "C6H12O6", "C9H9N"],
        "accepted_formula": ["C5H9NO2", "", "", ""],
        "consensus_formula": ["C5H9NO2", "C5H9NO2", "", "C9H9N"],   # 5: low confidence, no consensus
        "formula_source": ["buddy_confidence_score_le_0.01", "one_hop_network_consensus", "", "standard_library"],
        "network_support_score": ["", "0.8", "", ""],
    }).to_csv(d / hlp.EVERYTHING_BAGEL_FORMULA_FILE, sep="\t", index=False)
    _, ann = _eb_annotation(tmp_path)
    assert ann.loc["mx_1", "predicted_formula"] == "C5H9NO2"
    assert ann.loc["mx_1", "formula_source"] == "buddy_confidence_score_le_0.01"
    assert ann.loc["mx_5", "predicted_formula"] is None
    assert "mx_2" not in ann.index and "mx_3" not in ann.index    # isotope / filtered features
    from tools import annotation_types as annot
    integrated = ann.add_prefix("mx_").rename_axis("feature_id").reset_index()
    keys = [t.key for t in annot.detect_annotation_types(integrated, ["mx"])]
    assert not any("formula" in k for k in keys), keys


def test_standard_method_has_no_formula_columns(tmp_path):
    assert hlp.read_mx_formulas(str(tmp_path), "C18", "NEG", "standard").empty
