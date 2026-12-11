import pandas as pd

from tools import helpers as hlp


def test_parse_kegg_gene_ids_handles_prefixes_and_delimiters():
    # ';;' is always split (row-collapse separator), plus the configured delimiter
    assert hlp._parse_kegg_gene_ids("EC:7.1.2.2;;EC:7.2.2.1", ";;", "ec") == ["7.1.2.2", "7.2.2.1"]
    assert hlp._parse_kegg_gene_ids("K07498;;K18320", ",", "ko") == ["K07498", "K18320"]
    assert hlp._parse_kegg_gene_ids("ko:K00001,ko:K00002", ",", "ko") == ["K00001", "K00002"]
    # partial ECs, sentinels and junk are dropped; duplicates removed
    assert hlp._parse_kegg_gene_ids("EC:7.3.2.7;;EC:7.3.-.-;;EC:7.3.2.7", ";;", "ec") == ["7.3.2.7"]
    assert hlp._parse_kegg_gene_ids("Unassigned", ",", "ko") == []
    assert hlp._parse_kegg_gene_ids(None, ",", "ec") == []
    assert hlp._parse_kegg_gene_ids("EC:2.7.7.n1", ";;", "ec") == ["2.7.7.n1"]


def test_to_kegg_map_pathway_normalizes_namespaces():
    assert hlp._to_kegg_map_pathway("path:ko00860") == "path:map00860"
    assert hlp._to_kegg_map_pathway("path:ec00860") == "path:map00860"
    assert hlp._to_kegg_map_pathway("map00860") == "path:map00860"
    assert hlp._to_kegg_map_pathway("garbage") is None
    assert hlp._dedupe_map_pathways(
        ["path:map00860", "path:ko00860", "path:map01100"]
    ) == ["path:map00860", "path:map01100"]


def _mock_kegg(monkeypatch, link_tables, names):
    """Patch all KEGG network calls; returns {(target, prefix): ids requested}."""
    requested = {}

    def fake_link_lookup(ids, prefix, target="pathway", delay=0.2, batch_size=10, cache_path=None):
        requested[(target, prefix)] = list(ids)
        table = link_tables.get(target, {}).get(prefix, {})
        return {i: table.get(i, []) for i in ids}

    monkeypatch.setattr(hlp, "build_kegg_link_lookup", fake_link_lookup)
    monkeypatch.setattr(hlp, "fetch_kegg_list_cached",
                        lambda db, cache_path=None, **kw: names.get(db, {}))
    return requested


LINKS = {
    "pathway": {
        "ec:": {"6.6.1.1": ["path:map00860", "path:ec00860"]},
        "ko:": {
            "K03403": ["path:map00860", "path:ko00860", "path:ko01100"],
            "K07498": [],
            "K18320": ["path:ko00010"],
        },
        "cpd:": {"C00022": ["path:map00860"], "C00002": ["path:map00230"]},
    },
    "module": {
        "ko:": {"K03403": ["md:M00121"], "K18320": ["md:M00001"]},
        "cpd:": {"C00022": ["md:M00001", "md:M00002"], "C00002": ["md:M00049"]},
    },
    "reaction": {
        "ec:": {"6.6.1.1": ["rn:R03877"]},
        "ko:": {"K03403": ["rn:R03877"], "K18320": ["rn:R00200"]},
        "cpd:": {"C00022": ["rn:R00200"], "C00002": ["rn:R00086"]},
    },
}
NAMES = {
    "pathway": {"map00860": "Porphyrin metabolism", "map01100": "Metabolic pathways",
                "map00010": "Glycolysis / Gluconeogenesis", "map00230": "Purine metabolism"},
    "module": {"M00001": "Glycolysis (Embden-Meyerhof pathway)", "M00002": "Glycolysis, core module",
               "M00121": "Heme biosynthesis"},
    "reaction": {"R03877": "magnesium chelatase", "R00200": "pyruvate kinase"},
}


def test_kegg_annotation_assigns_pathway_module_and_reaction_levels(monkeypatch, tmp_path):
    df = pd.DataFrame(
        {
            "tx_ECnum": ["EC:6.6.1.1", None, "EC:1.1.1.-", None, None],
            "tx_KOfam_ACC": ["K03403", "K07498;;K18320", None, None, None],
            "mx_kegg_compound": [None, None, None, "C00022", "C00002"],
        },
        index=["tx_g1", "tx_g2", "tx_g3", "mx_pyr", "mx_atp"],
    )
    requested = _mock_kegg(monkeypatch, LINKS, NAMES)

    out = hlp.add_kegg_pathway_annotations(
        df,
        cache_dir=tmp_path,
        compound_cols=["mx_kegg_compound"],
        ec_cols={"tx_ECnum": ";;"},
        ko_cols={"tx_KOfam_ACC": ","},
    )

    # Clean IDs are sent to KEGG (no 'EC:' prefix, no partial ECs, ';;' split)
    assert requested[("pathway", "ec:")] == ["6.6.1.1"]
    assert requested[("pathway", "ko:")] == ["K03403", "K07498", "K18320"]

    # --- pathway level: both data types, one map##### namespace, global maps kept
    assert out.loc["tx_g1", "kegg_pathway"] == "path:map00860;path:map01100"
    assert out.loc["tx_g2", "kegg_pathway"] == "path:map00010"
    assert pd.isna(out.loc["tx_g3", "kegg_pathway"])
    assert out.loc["mx_pyr", "kegg_pathway"] == "path:map00860"
    assert out.loc["tx_g1", "kegg_pathway_name"] == "Porphyrin metabolism;Metabolic pathways"

    # --- module level: bare M##### IDs, names aligned by position
    assert out.loc["tx_g1", "kegg_module"] == "M00121"
    assert out.loc["tx_g2", "kegg_module"] == "M00001"
    assert out.loc["mx_pyr", "kegg_module"] == "M00001;M00002"
    assert out.loc["mx_pyr", "kegg_module_name"] == "Glycolysis (Embden-Meyerhof pathway);Glycolysis, core module"

    # --- reaction level: EC + KO deduplicated, shared with the metabolite
    assert out.loc["tx_g1", "kegg_reaction"] == "R03877"
    assert out.loc["tx_g2", "kegg_reaction"] == "R00200"
    assert out.loc["mx_pyr", "kegg_reaction"] == "R00200"
    assert out.loc["mx_pyr", "kegg_reaction_name"] == "pyruvate kinase"

    # currency compounds (ATP) are not linked at any level
    for target in ("pathway", "module", "reaction"):
        assert "C00002" not in requested.get((target, "cpd:"), [])
    assert pd.isna(out.loc["mx_atp", "kegg_pathway"])
    assert pd.isna(out.loc["mx_atp", "kegg_module"])
    assert pd.isna(out.loc["mx_atp", "kegg_reaction"])


def test_log_annotation_coverage_reports_fraction_per_data_type():
    df = pd.DataFrame(
        {
            "kegg_module": ["M00001", "Unassigned", None, "M00002;M00003"],
            "metacyc_pathway": ["PWY-1", "PWY-1;PWY-2", None, ""],
        },
        index=["tx_a", "tx_b", "mx_c", "mx_d"],
    )
    table = hlp.log_annotation_coverage(df)
    assert table.loc["kegg_module", "tx (n=2)"] == "1 (50.0%)"
    assert table.loc["kegg_module", "mx (n=2)"] == "1 (50.0%)"
    assert table.loc["metacyc_pathway", "tx (n=2)"] == "2 (100.0%)"
    assert table.loc["metacyc_pathway", "mx (n=2)"] == "0 (0.0%)"
