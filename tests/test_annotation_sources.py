"""Annotation sources: JGI tables, GO propagation, GNPS library filter, ModelSEED, KEGG relevance.

No network: every KEGG / GO / ModelSEED fetcher is mocked or served from a synthetic cache file.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests

from tools import annotation_types as annot
from tools import helpers as hlp


# ---- JGI annotation tables ---------------------------------------------------------------------

def test_jgi_tables_keep_id_name_pairs_aligned_and_read_null_token(tmp_path):
    (tmp_path / "go_annotation_table.tsv").write_text(
        "proteinId\tgotermId\tgoName\tgotermType\tgoAcc\n"
        "985\t5816\tNADH dehydrogenase (ubiquinone) activity\tmolecular_function\tGO:0008137\n"
        "985\t9320\tmembrane\tcellular_component\tGO:0016020\n"
        "985\t1\tiron ion binding\tmolecular_function\tGO:0005506\n"
        "526\t9320\tmembrane\tcellular_component\tGO:0016020\n"
    )
    (tmp_path / "ipr_annotation_table.tsv").write_text(
        "proteinId\tiprId\tiprDesc\tdomainDb\tdomainId\tdomainDesc\n"
        "526\tIPR000620\tEamA domain\tHMMPfam\tPF00892\tEamA-like transporter family\n"
        "526\t\\N\t\\N\tSUPERFAMILY\tSSF103481\t\\N\n"
    )
    out = hlp._process_generic_annotations(str(tmp_path), "proteinId", "proteinId").set_index("proteinId")

    ids = out.loc[985, "goAcc"].split(";;")
    names = out.loc[985, "goName"].split(";;")
    assert dict(zip(ids, names)) == {
        "GO:0005506": "iron ion binding",
        "GO:0008137": "NADH dehydrogenase (ubiquinone) activity",
        "GO:0016020": "membrane",
    }
    assert out.loc[526, "iprId"] == "IPR000620" and out.loc[526, "iprDesc"] == "EamA domain"
    assert out.loc[526, "domainId"] == "PF00892;;SSF103481"
    assert out.loc[526, "domainDesc"] == "EamA-like transporter family;;"
    assert "\\N" not in out.to_string()


# ---- GO propagation ----------------------------------------------------------------------------

OBO = """format-version: 1.2

[Term]
id: GO:0008150
name: biological_process
namespace: biological_process

[Term]
id: GO:0000002
name: parent process
is_a: GO:0008150 ! biological_process

[Term]
id: GO:0000003
name: container process
is_a: GO:0008150 ! biological_process

[Term]
id: GO:0000004
name: regulated process
is_a: GO:0008150 ! biological_process

[Term]
id: GO:0000001
name: child process
alt_id: GO:0000099
is_a: GO:0000002 ! parent process
relationship: part_of GO:0000003 ! container process
relationship: regulates GO:0000004 ! regulated process

[Term]
id: GO:0000005
name: obsolete thing
is_obsolete: true

[Term]
id: GO:0000006
name: obsolete replaced thing
is_obsolete: true
replaced_by: GO:0000002

[Typedef]
id: part_of
name: part of
"""


def _write_obo(directory):
    path = directory / "go-basic.obo"
    path.write_text(OBO)
    return path


def test_parse_go_obo_and_ancestors(tmp_path):
    ont = hlp.parse_go_obo(_write_obo(tmp_path))
    assert ont["names"]["GO:0000001"] == "child process"
    assert ont["parents"]["GO:0000001"] == {"GO:0000002", "GO:0000003"}     # is_a + part_of only
    assert ont["primary"] == {"GO:0000099": "GO:0000001", "GO:0000006": "GO:0000002"}
    assert ont["obsolete"] == {"GO:0000005"}
    assert hlp.go_ancestors("GO:0000001", ont["parents"]) == {"GO:0000002", "GO:0000003", "GO:0008150"}


def test_go_propagation_adds_ancestors_without_namespace_roots(tmp_path):
    ont = hlp.parse_go_obo(_write_obo(tmp_path))
    df = pd.DataFrame({
        "tx_goAcc": ["GO:0000099", "GO:0000005", "GO:0000006,GO:0008150", "", None],
        "tx_goName": ["old child name", "obsolete thing", "", "", None],
    }, index=["tx_a", "tx_b", "tx_c", "tx_d", "tx_e"])
    out = hlp.propagate_go_annotations(df, [("tx_goAcc", "tx_goName")], ont)

    assert out.loc["tx_a", "tx_goAcc"] == "GO:0000001;;GO:0000002;;GO:0000003"
    assert out.loc["tx_a", "tx_goName"] == "child process;;parent process;;container process"
    assert pd.isna(out.loc["tx_b", "tx_goAcc"])                              # obsolete, no replacement
    assert out.loc["tx_c", "tx_goAcc"] == "GO:0000002"                       # replaced_by, root dropped
    assert out.loc["tx_d", "tx_goAcc"] == "" and pd.isna(out.loc["tx_e", "tx_goAcc"])


def test_go_obo_is_read_from_cache_without_network(tmp_path, monkeypatch):
    _write_obo(tmp_path)

    def no_network(*args, **kwargs):
        raise AssertionError("network access")

    monkeypatch.setattr(requests, "get", no_network)
    assert hlp.fetch_go_basic_obo(tmp_path) == tmp_path / "go-basic.obo"


# ---- GNPS library filter, compound key, m/z and RT ------------------------------------------

def _write_mx_inputs(root, with_planar=True):
    chrom = root / "HILIC"
    chrom.mkdir(parents=True)
    pd.DataFrame({
        "row ID": [1, 2, 3, 4, 5],
        "row m/z": [116.0706, 120.5, 180.06, 116.0707, 300.1],
        "row retention time": [2.1, 3.4, 5.0, 2.6, 7.7],
        "s1.mzML Peak height": [10, 20, 30, 40, 50],
    }).to_csv(chrom / "study_positive_peak-height-filtered-3x-exctrl.csv", index=False)
    hits = pd.DataFrame({
        "#Scan#": [1, 1, 2, 2, 3, 3, 4],
        "MQScore": [0.95, 0.80, 0.90, 0.60, 0.99, 0.85, 0.91],
        "SharedPeaks": [10, 7, 3, 12, 8, 9, 6],
        "Compound_Name": ["D-proline", "L-proline", "low peaks", "low cosine", "no structure", "glucose",
                          "proline isomer"],
        "InChIKey": ["ONIBWKKTOPOVIA-SCSAIBSYSA-N", "ONIBWKKTOPOVIA-BYPYZUCNSA-N", "AAAAAAAAAAAAAA-UHFFFAOYSA-N",
                     "BBBBBBBBBBBBBB-UHFFFAOYSA-N", "N/A", "WQZGKKKJIJFFOK-GASJEMHNSA-N",
                     "ONIBWKKTOPOVIA-UHFFFAOYSA-N"],
        "superclass": ["Organic acids", "Organic acids", "x", "y", "N/A", "Organic oxygen compounds",
                       "Organic acids"],
    })
    if with_planar:
        hits["InChIKey-Planar"] = hits["InChIKey"].str[:14].where(hits["InChIKey"] != "N/A", "N/A")
    (chrom / "library").mkdir()
    hits.to_csv(chrom / "library" / "study_positive_gnps2-fbmn-library-results.tsv", sep="\t", index=False)


# Synthetic ModelSEED compounds: D-/L-proline (exact keys), glucose only as a protonation variant
# and without a KEGG alias, galactose (a stereoisomer of glucose) with one, and an obsolete
# duplicate of D-proline that must never be used.
MS_COMPOUNDS = pd.DataFrame({
    "id": ["cpd00567", "cpd00129", "cpd00027", "cpd00108", "cpd99999"],
    "inchikey": ["ONIBWKKTOPOVIA-SCSAIBSYSA-N", "ONIBWKKTOPOVIA-BYPYZUCNSA-N", "WQZGKKKJIJFFOK-GASJEMHNSA-O",
                 "WQZGKKKJIJFFOK-SVZMEOIVSA-N", "ONIBWKKTOPOVIA-SCSAIBSYSA-N"],
    "aliases": ["KEGG: C00763|ChEBI: 16313", "KEGG: C00148", "ChEBI: 4167", "KEGG: C00124",
                "KEGG: C99999"],
    "is_obsolete": [0, 0, 0, 0, 1],
})


def _mx_annotation(tmp_path, monkeypatch, **kw):
    (tmp_path / "out").mkdir(exist_ok=True)
    MS_COMPOUNDS.to_csv(tmp_path / "out" / "modelseed_compounds.tsv", sep="\t", index=False)
    raw = hlp.get_mx_data(str(tmp_path), "", "raw_data.csv", "HILIC", "POS")
    return hlp.generate_mx_annotation_table(
        raw_data=raw, dataset_raw_dir=str(tmp_path), polarity="POS", chromatography="HILIC",
        output_dir=str(tmp_path / "out"), output_filename="annotation_table.csv", inchikey_col="InChIKey", **kw,
    )


def test_library_filter_and_compound_key(tmp_path, monkeypatch):
    _write_mx_inputs(tmp_path)
    ann = _mx_annotation(tmp_path, monkeypatch)

    # raw matrix has no m/z or RT columns; the annotation table has them as numbers
    assert {"mz", "rt"} <= set(ann.columns)
    assert ann.loc["mx_1", "mz"] == pytest.approx(116.0706) and ann.loc["mx_4", "rt"] == pytest.approx(2.6)
    assert pd.api.types.is_float_dtype(ann["mz"]) and pd.api.types.is_float_dtype(ann["library_score"])

    # both passing hits pooled; key = planar InChIKey of the best hit
    assert ann.loc["mx_1", "Compound_Name"] == "D-proline;;L-proline"
    assert ann.loc["mx_1", "compound_key"] == "ONIBWKKTOPOVIA"
    assert ann.loc["mx_1", "compound_hit"] == "D-proline" and ann.loc["mx_1", "compound_hit_rank"] == 1
    assert ann.loc["mx_1", "library_score"] == pytest.approx(0.95)
    # mx_2: one hit fails SharedPeaks, the other fails MQScore -> unannotated
    assert ann.loc["mx_2", "Compound_Name"] is None
    assert ann.loc["mx_2", "compound_key"] == "" and pd.isna(ann.loc["mx_2", "library_score"])
    # mx_3: the best hit has no structure -> key from the best structure-bearing hit
    assert ann.loc["mx_3", "compound_key"] == "WQZGKKKJIJFFOK"
    assert ann.loc["mx_3", "compound_hit"] == "glucose" and ann.loc["mx_3", "compound_hit_rank"] == 1
    assert ann.loc["mx_3", "library_score"] == pytest.approx(0.99)
    assert ann.loc["mx_3", "superclass"] == "Organic oxygen compounds"   # 'N/A' is not pooled
    # the same compound measured twice shares one key
    assert ann.loc["mx_4", "compound_key"] == ann.loc["mx_1", "compound_key"]
    assert ann.loc["mx_5", "compound_key"] == ""

    # ontology IDs come from the best hit only (the pooled L-proline hit is display only),
    # obsolete compounds are never used, and each database uses its strictest matching tier
    assert ann.loc["mx_1", "modelseed_id"] == "cpd00567" and ann.loc["mx_1", "modelseed_match"] == "exact"
    assert ann.loc["mx_1", "kegg_compound"] == "C00763" and ann.loc["mx_1", "kegg_match"] == "exact"
    # stereo-free library key: every stereoisomer of the skeleton
    assert ann.loc["mx_4", "modelseed_id"] == "cpd00129;cpd00567" and ann.loc["mx_4", "modelseed_match"] == "planar"
    assert ann.loc["mx_4", "kegg_compound"] == "C00148;C00763"
    # glucose: ModelSEED via the protonation tier; KEGG only through the planar skeleton
    assert ann.loc["mx_3", "modelseed_id"] == "cpd00027" and ann.loc["mx_3", "modelseed_match"] == "protonation"
    assert ann.loc["mx_3", "kegg_compound"] == "C00124" and ann.loc["mx_3", "kegg_match"] == "planar"
    for col in ("modelseed_id", "modelseed_match", "kegg_compound", "kegg_match"):
        assert ann.loc["mx_2", col] is None and ann.loc["mx_5", col] is None

    relaxed = _mx_annotation(tmp_path, monkeypatch, library_filter={"min_cosine": 0.5, "min_shared_peaks": 3})
    assert relaxed.loc["mx_2", "compound_key"] == "AAAAAAAAAAAAAA"


def test_compound_hit_falls_back_only_to_a_near_tie_known_to_a_database(tmp_path):
    MS_COMPOUNDS.to_csv(tmp_path / "modelseed_compounds.tsv", sep="\t", index=False)
    index = hlp.build_compound_index(tmp_path / "modelseed_compounds.tsv")
    hits = pd.DataFrame({
        "metabolite_id": ["f1", "f1", "f1", "f2", "f2", "f3", "f3", "f4"],
        "MQScore": [0.95, 0.93, 0.92, 0.95, 0.85, 0.95, 0.94, 0.90],
        "SharedPeaks": [8] * 8,
        "Compound_Name": ["proline tautomer", "proline tautomer - 40 eV", "D-proline", "unknown", "D-proline",
                          "D-proline", "L-proline", "only unknown"],
        "InChIKey": ["CCCCCCCCCCCCCC-UHFFFAOYSA-N", "CCCCCCCCCCCCCC-UHFFFAOYSA-N", "ONIBWKKTOPOVIA-SCSAIBSYSA-N",
                     "DDDDDDDDDDDDDD-UHFFFAOYSA-N",
                     "ONIBWKKTOPOVIA-SCSAIBSYSA-N", "ONIBWKKTOPOVIA-SCSAIBSYSA-N", "ONIBWKKTOPOVIA-BYPYZUCNSA-N",
                     "EEEEEEEEEEEEEE-UHFFFAOYSA-N"],
    })
    out = hlp.choose_compound_hits(hits, "InChIKey", index, fallback_margin=0.05)
    # f1: the best hit (listed twice) is in neither database; D-proline, 0.03 lower and the second
    # distinct compound, defines the compound everywhere
    assert out.loc["f1", ["compound_key", "compound_hit", "compound_hit_rank", "modelseed_id", "kegg_compound"]] \
        .tolist() == ["ONIBWKKTOPOVIA", "D-proline", 2, "cpd00567", "C00763"]
    assert out.loc["f1", "library_score"] == pytest.approx(0.95)
    # f2: the known hit is 0.10 lower (outside the margin): the best hit stays, unmatched
    assert out.loc["f2", "compound_hit_rank"] == 1 and out.loc["f2", "compound_key"] == "DDDDDDDDDDDDDD"
    assert out.loc["f2", "modelseed_id"] is None and out.loc["f2", "kegg_compound"] is None
    # f3: the best hit is known, so a close second hit is never used
    assert out.loc["f3", "compound_hit"] == "D-proline" and out.loc["f3", "compound_hit_rank"] == 1
    # f4: nothing known at all: its only hit, unmatched
    assert out.loc["f4", "compound_key"] == "EEEEEEEEEEEEEE" and out.loc["f4", "modelseed_match"] is None
    # margin 0: best hit only
    strict = hlp.choose_compound_hits(hits, "InChIKey", index, fallback_margin=0)
    assert strict.loc["f1", "compound_hit_rank"] == 1 and strict.loc["f1", "modelseed_id"] is None


def test_compound_matching_settings():
    assert hlp.compound_matching_settings(None) == {"fallback_margin": 0.1}
    assert hlp.compound_matching_settings({"fallback_margin": None}) == {"fallback_margin": 0.0}
    for bad in ({"fallback_margin": -0.1}, {"fallback_margin": "0.05"}, {"fallback_margin": 1}, {"margin": 0.1}):
        with pytest.raises(ValueError):
            hlp.compound_matching_settings(bad)


def test_compound_key_without_planar_column_uses_inchikey_prefix(tmp_path, monkeypatch):
    _write_mx_inputs(tmp_path, with_planar=False)
    ann = _mx_annotation(tmp_path, monkeypatch)
    assert ann.loc["mx_1", "compound_key"] == "ONIBWKKTOPOVIA"
    assert ann.loc["mx_3", "compound_key"] == "WQZGKKKJIJFFOK"


def test_library_filter_can_be_disabled_or_skip_one_threshold(tmp_path, monkeypatch):
    _write_mx_inputs(tmp_path)
    # disabled: every hit is an identification; mx_2's best hit is the higher-MQScore one
    off = _mx_annotation(tmp_path, monkeypatch, library_filter={"enabled": False})
    assert off.loc["mx_2", "Compound_Name"] == "low cosine;;low peaks"
    assert off.loc["mx_2", "compound_key"] == "AAAAAAAAAAAAAA"
    assert off.loc["mx_2", "library_score"] == pytest.approx(0.90)
    # a null threshold is not applied: only MQScore >= 0.7 is checked
    cosine_only = _mx_annotation(tmp_path, monkeypatch, library_filter={"min_shared_peaks": None})
    assert cosine_only.loc["mx_2", "Compound_Name"] == "low peaks"
    hits = pd.DataFrame({"#Scan#": [1, 2], "SharedPeaks": [10, 2]})          # no MQScore column needed
    assert hlp.filter_library_hits(hits, None, 6)["#Scan#"].tolist() == [1]


def test_library_filter_settings_reject_bad_values():
    assert hlp.library_filter_settings(None) == hlp.MX_LIBRARY_FILTER_DEFAULTS
    with pytest.raises(ValueError, match="enabled must be true or false"):
        hlp.library_filter_settings({"enabled": "no"})
    with pytest.raises(ValueError, match="number or null"):
        hlp.library_filter_settings({"min_cosine": "0.7"})
    with pytest.raises(ValueError, match="Unknown key"):
        hlp.library_filter_settings({"min_score": 0.5})


def test_library_filter_requires_score_columns():
    with pytest.raises(ValueError, match="MQScore"):
        hlp.filter_library_hits(pd.DataFrame({"#Scan#": [1], "SharedPeaks": [10]}))


# ---- ModelSEED -----------------------------------------------------------------------------------

def test_modelseed_pipe_field_splits_sources_before_entries():
    parsed = hlp._parse_pipe_field("MetaCyc: A (..); B (..)|KEGG: rn00330 (..); rn00791 (..)")
    assert parsed == {"MetaCyc": ["A (..)", "B (..)"], "KEGG": ["rn00330 (..)", "rn00791 (..)"]}

    parsed = hlp._parse_pipe_field(
        "MetaCyc: PWY-4041 (&gamma;-glutamyl cycle); PWY-1 (a (b; c))|KEGG: rn00480 (Glutathione metabolism)")
    assert parsed["MetaCyc"] == ["PWY-4041 (γ-glutamyl cycle)", "PWY-1 (a (b, c))"]
    assert parsed["KEGG"] == ["rn00480 (Glutathione metabolism)"]


def test_modelseed_reactions_from_ecs_and_compounds_skip_obsolete_and_currency(tmp_path):
    cache = tmp_path / "modelseed_reactions.tsv"
    pd.DataFrame({
        "id": ["rxn1", "rxn2", "rxn9"],
        "compound_ids": ["cpd00002;cpd00182", "cpd00001;cpd00182", "cpd00182"],
        "ec_numbers": ["2.7.4.3", "2.7.4.3|1.1.1.-", "2.7.4.3"],
        "is_obsolete": [0, 0, 1],
    }).to_csv(cache, sep="\t", index=False)
    ec_to_rxn = hlp._build_ec_to_rxn(cache)
    assert ec_to_rxn == {"2.7.4.3": {"rxn1", "rxn2"}}                     # obsolete rxn9, partial EC dropped
    assert hlp.ec_cell_to_modelseed_rxns("EC:2.7.4.3;;EC:1.1.1.-", ",", ec_to_rxn) == "rxn1;rxn2"
    assert hlp.ec_cell_to_modelseed_rxns("1.1.1.-", ",", ec_to_rxn) is None
    cpd_to_rxn = hlp._build_cpd_to_rxn(cache)
    assert cpd_to_rxn == {"cpd00182": {"rxn1", "rxn2"}}                    # ATP and water never linked


def test_resolve_compound_tiers_and_no_name_matching(tmp_path):
    MS_COMPOUNDS.to_csv(tmp_path / "modelseed_compounds.tsv", sep="\t", index=False)
    index = hlp.build_compound_index(tmp_path / "modelseed_compounds.tsv")
    exact = hlp.resolve_compound("ONIBWKKTOPOVIA-SCSAIBSYSA-N", "ONIBWKKTOPOVIA", index)
    assert exact == {"modelseed_id": "cpd00567", "modelseed_match": "exact",
                     "kegg_compound": "C00763", "kegg_match": "exact"}
    # a protonation variant of D-proline still resolves to D-proline only
    assert hlp.resolve_compound("ONIBWKKTOPOVIA-SCSAIBSYSA-M", "ONIBWKKTOPOVIA", index)["modelseed_match"] \
        == "protonation"
    # only a planar key (no full InChIKey from the library): planar tier
    planar = hlp.resolve_compound("", "ONIBWKKTOPOVIA", index)
    assert planar["modelseed_id"] == "cpd00129;cpd00567" and planar["modelseed_match"] == "planar"
    assert hlp.resolve_compound(None, "", index) == {"modelseed_id": None, "modelseed_match": None,
                                                     "kegg_compound": None, "kegg_match": None}


def test_gene_id_column_check_warns_on_kog_ids_in_ko_column(caplog):
    df = pd.DataFrame({"kogid": ["KOG0001", "KOG1234;;KOG0002"], "ecNum": ["1.1.1.1", "1.1.1.-"]})
    with caplog.at_level("WARNING"):
        assert hlp._check_gene_id_column(df, "kogid", ";", "ko", "kegg_id_col") == 0
    assert "holds no KEGG KO accessions" in caplog.text
    assert hlp._check_gene_id_column(df, "ecNum", ";", "ec", "ec_number_col") == 1
    assert hlp._check_gene_id_column(df, "missing", ";", "ec", "ec_number_col") == 0


# ---- KEGG relevance: BRITE categories and genome support ------------------------------------------

BRITE = {"name": "br08901", "children": [
    {"name": "Metabolism", "children": [
        {"name": "Global and overview maps", "children": [{"name": "01100  Metabolic pathways"}]},
        {"name": "Carbohydrate metabolism", "children": [{"name": "00010  Glycolysis / Gluconeogenesis"}]},
        {"name": "Biosynthesis of other secondary metabolites",
         "children": [{"name": "00333  Prodigiosin biosynthesis"}, {"name": "00401  Novobiocin biosynthesis"}]},
    ]},
    {"name": "Organismal Systems", "children": [
        {"name": "Environmental adaptation", "children": [{"name": "04714  Thermogenesis"}]},
    ]},
    {"name": "Human Diseases", "children": [
        {"name": "Cancer: overview", "children": [{"name": "05200  Pathways in cancer"}]},
    ]},
]}


def test_parse_kegg_pathway_hierarchy():
    cats = hlp.parse_kegg_pathway_hierarchy(BRITE)
    assert cats == {"map01100": "Metabolism", "map00010": "Metabolism", "map00333": "Metabolism",
                    "map00401": "Metabolism", "map04714": "Organismal Systems", "map05200": "Human Diseases"}


def test_kegg_category_filter_drops_pathways_and_aligned_names(monkeypatch):
    monkeypatch.setattr(hlp, "fetch_kegg_pathway_categories_cached",
                        lambda cache_path=None, **kw: hlp.parse_kegg_pathway_hierarchy(BRITE))
    df = pd.DataFrame({
        "kegg_pathway": ["path:map00010;path:map04714;path:map05200", "path:map04714", None],
        "kegg_pathway_name": ["Glycolysis;Thermogenesis;Pathways in cancer", "Thermogenesis", None],
    }, index=["mx_a", "mx_b", "tx_c"])
    out = hlp.filter_kegg_annotations(df, exclude_categories=["Human Diseases", "Organismal Systems"])
    assert out.loc["mx_a", "kegg_pathway"] == "path:map00010"
    assert out.loc["mx_a", "kegg_pathway_name"] == "Glycolysis"
    assert pd.isna(out.loc["mx_b", "kegg_pathway"]) and pd.isna(out.loc["mx_b", "kegg_pathway_name"])


LINKS = {
    "pathway": {
        "cpd:": {"C00100": ["path:map00010", "path:map00333", "path:map00401", "path:map04714"]},
        "ec:": {"1.1.1.1": ["path:map00010", "path:ec00010"], "3.3.3.3": ["path:map00333"]},
    },
    "module": {"cpd:": {"C00100": ["md:M00001", "md:M00999"]}, "ec:": {"1.1.1.1": ["md:M00001"]}},
    "reaction": {"cpd:": {"C00100": ["rn:R00001", "rn:R00999"]}, "ec:": {"1.1.1.1": ["rn:R00001"]}},
}
NAMES = {
    "pathway": {"map00010": "Glycolysis", "map00333": "Prodigiosin biosynthesis",
                "map00401": "Novobiocin biosynthesis", "map04714": "Thermogenesis"},
    "module": {"M00001": "Glycolysis module", "M00999": "Bacterial module"},
    "reaction": {"R00001": "reaction one", "R00999": "reaction two"},
}


def _mock_kegg(monkeypatch):
    def fake_link_lookup(ids, prefix, target="pathway", delay=0.2, batch_size=10, cache_path=None):
        table = LINKS.get(target, {}).get(prefix, {})
        return {i: table.get(i, []) for i in ids}

    monkeypatch.setattr(hlp, "build_kegg_link_lookup", fake_link_lookup)
    monkeypatch.setattr(hlp, "fetch_kegg_list_cached", lambda db, cache_path=None, **kw: NAMES.get(db, {}))
    monkeypatch.setattr(hlp, "fetch_kegg_pathway_categories_cached",
                        lambda cache_path=None, **kw: hlp.parse_kegg_pathway_hierarchy(BRITE))


def _datasets(with_tx=True):
    tx_ann = pd.DataFrame({
        "goAcc": ["GO:0000099", ""],
        "goName": ["child process", ""],
        "ecNum": ["1.1.1.1", "3.3.3.3"],
        "modelseed_rxn": ["rxn1", "rxn3"],
    }, index=pd.Index(["tx_g1", "tx_g2"], name="proteinId"))   # tx_g2 is annotated but not measured
    mx_ann = pd.DataFrame({
        "Compound_Name": ["compound one", None],
        "InChiKey": ["KEY-ONE;;KEY-TWO", None],
        "modelseed_id": ["cpd00100", None],
        "modelseed_match": ["exact", None],
        "kegg_compound": ["C00100", None],
        "kegg_match": ["exact", None],
        "mz": [116.07, 130.2],
        "rt": [2.1, 4.4],
        "compound_key": ["ONIBWKKTOPOVIA", ""],
        "library_score": [0.95, np.nan],
    }, index=pd.Index(["mx_m1", "mx_m2"], name="metabolome_id"))
    tx = SimpleNamespace(dataset_name="tx", annotation_table=tx_ann, ec_number_col="ecNum", ec_delimiter=",",
                         kegg_id_col="ko", kegg_id_delimiter=",")
    mx = SimpleNamespace(dataset_name="mx", annotation_table=mx_ann, inchikey_col="InChIKey")
    return [tx, mx] if with_tx else [mx]


def _annotate(tmp_path, datasets, features, config=None):
    cache = tmp_path / "cache"
    cache.mkdir(exist_ok=True)
    # rxn1: gene tx_g1 + metabolite; rxn2: metabolite only; rxn3: metabolite + unmeasured gene tx_g2;
    # rxn9: obsolete. 'Degradation' is a MetaCyc class, not a pathway.
    pd.DataFrame({
        "id": ["rxn1", "rxn2", "rxn3", "rxn9"],
        "name": ["alcohol dehydrogenase", "reaction two", "reaction three", "obsolete reaction"],
        "pathways": ["MetaCyc: PWY-1 (pathway one); Degradation (Degradation)|KEGG: rn00010 (Glycolysis)",
                     "MetaCyc: PWY-2 (pathway two)", "MetaCyc: PWY-3 (pathway three)", "MetaCyc: PWY-9 (old)"],
        "compound_ids": ["cpd00100;cpd00001", "cpd00100;cpd00200", "cpd00100;cpd00300", "cpd00100"],
        "ec_numbers": ["1.1.1.1", None, "3.3.3.3", "1.1.1.1"],
        "is_obsolete": [0, 0, 0, 1],
    }).to_csv(cache / "modelseed_reactions.tsv", sep="\t", index=False)
    pd.DataFrame({
        "id": ["PWY-1", "PWY-2", "PWY-3", "PWY-9", "Degradation"],
        "name": ["pathway <i>one</i>", "pathway two", "pathway three", "old", ""],
        "reactions": ["R1", "R2", "R3", "R9", ""],
        "parent": ["Degradation", "Degradation", "Degradation", "Degradation", ""],
    }).to_csv(cache / "metacyc_pathways.tsv", sep="\t", index=False)
    pd.DataFrame({
        "Class": ["Carbohydrates", "Experimental Subsystems", "Carbohydrates"],
        "Sub-class": ["Central carbohydrate metabolism", "-", "-"],
        "Name": ["Glycolysis_and_Gluconeogenesis", "Exp_one", "Sub_two"],
        "Role": ["Alcohol dehydrogenase (EC 1.1.1.1)", "x", "y"],
        "Reaction": ["rxn1", "rxn1", "rxn2"],
    }).to_csv(cache / "seed_subsystems.tsv", sep="\t", index=False)
    _write_obo(cache)
    integrated = pd.DataFrame(np.ones((len(features), 2)), index=features, columns=["s1", "s2"])
    return hlp.annotate_integrated_features(integrated, datasets=datasets, cache_dir=str(cache),
                                            annotation_config=config).set_index("feature_id")


def test_annotate_keeps_only_organism_relevant_kegg_terms(tmp_path, monkeypatch):
    _mock_kegg(monkeypatch)
    out = _annotate(tmp_path, _datasets(), ["tx_g1", "mx_m1", "mx_m2"])

    # map04714: Organismal Systems; map00401, M00999, R00999: no tx gene;
    # map00333 is kept because the unmeasured gene tx_g2 links to it
    assert out.loc["mx_m1", "kegg_pathway"] == "path:map00010;path:map00333"
    assert out.loc["mx_m1", "kegg_pathway_name"] == "Glycolysis;Prodigiosin biosynthesis"
    assert out.loc["mx_m1", "kegg_module"] == "M00001"
    assert out.loc["mx_m1", "kegg_reaction"] == "R00001"
    assert out.loc["tx_g1", "kegg_pathway"] == "path:map00010"
    # GO propagated from the cached ontology
    assert out.loc["tx_g1", "tx_goAcc"] == "GO:0000001;;GO:0000002;;GO:0000003"
    # one row per feature; measurement columns numeric, compound key '' when absent
    assert out.index.tolist() == ["tx_g1", "mx_m1", "mx_m2"]
    assert pd.api.types.is_float_dtype(out["mx_mz"]) and pd.isna(out.loc["tx_g1", "mx_mz"])
    assert out.loc["mx_m1", "mx_rt"] == pytest.approx(2.1)
    assert out.loc["tx_g1", "mx_compound_key"] == "" and out.loc["mx_m2", "mx_compound_key"] == ""
    assert out.loc["mx_m1", "mx_compound_key"] == "ONIBWKKTOPOVIA"
    assert out.loc["mx_m2", "kegg_pathway"] == "Unassigned"

    # ModelSEED layer: EC -> rxn (genes) and cpd -> rxn (metabolites); rxn2, PWY-2 and Sub_two are
    # reached only by the metabolite and removed; rxn3 is kept through the unmeasured gene tx_g2;
    # obsolete rxn9, the MetaCyc class 'Degradation' and the experimental subsystem never appear
    assert out.loc["tx_g1", "modelseed_reaction"] == "rxn1"
    assert out.loc["mx_m1", "modelseed_reaction"] == "rxn1;rxn3"
    assert out.loc["mx_m1", "modelseed_reaction_name"] == "alcohol dehydrogenase;reaction three"
    assert out.loc["tx_g1", "metacyc_pathway"] == "PWY-1"
    assert out.loc["mx_m1", "metacyc_pathway"] == "PWY-1;PWY-3"
    assert out.loc["mx_m1", "metacyc_pathway_name"] == "pathway one;pathway three"
    assert out.loc["mx_m1", "seed_subsystem"] == "Glycolysis_and_Gluconeogenesis"
    assert out.loc["mx_m1", "seed_subsystem_name"] == \
        "Glycolysis and Gluconeogenesis (Carbohydrates > Central carbohydrate metabolism)"
    assert out.loc["mx_m2", "modelseed_reaction"] == "Unassigned"

    types = {a.key for a in annot.detect_annotation_types(out.reset_index(), ["tx", "mx"])}
    assert "tx_goAcc" in types and not types & {"mx_mz", "mx_rt", "mx_compound_key", "mx_library_score"}
    assert {"modelseed_reaction", "metacyc_pathway", "seed_subsystem"} <= types
    assert not types & {"tx_modelseed_rxn", "mx_kegg_compound", "mx_modelseed_match", "mx_kegg_match"}


def test_annotation_config_switches(tmp_path, monkeypatch):
    _mock_kegg(monkeypatch)
    out = _annotate(tmp_path, _datasets(), ["tx_g1", "mx_m1"],
                    config={"go_propagation": False, "exclude_kegg_categories": [],
                            "require_genome_support": False})
    assert out.loc["mx_m1", "kegg_pathway"] == "path:map00010;path:map00333;path:map00401;path:map04714"
    assert out.loc["mx_m1", "kegg_module"] == "M00001;M00999"
    assert out.loc["mx_m1", "modelseed_reaction"] == "rxn1;rxn2;rxn3"
    assert out.loc["mx_m1", "metacyc_pathway"] == "PWY-1;PWY-2;PWY-3"
    assert out.loc["tx_g1", "tx_goAcc"] == "GO:0000099"


def test_genome_support_is_skipped_without_gene_datasets(tmp_path, monkeypatch, caplog):
    _mock_kegg(monkeypatch)
    with caplog.at_level("INFO"):
        out = _annotate(tmp_path, _datasets(with_tx=False), ["mx_m1"])
    assert "no tx/px dataset" in caplog.text
    # only the category filter applies
    assert out.loc["mx_m1", "kegg_pathway"] == "path:map00010;path:map00333;path:map00401"
    assert out.loc["mx_m1", "kegg_module"] == "M00001;M00999"
    assert out.loc["mx_m1", "modelseed_reaction"] == "rxn1;rxn2;rxn3"
