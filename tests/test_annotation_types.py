"""Annotation-type detection on JGI Phycocosm/Phytozome-format feature annotation tables."""
import numpy as np
import pandas as pd

from tools import annotation_types as annot


def _phycocosm_table() -> pd.DataFrame:
    """Feature annotation table as written for JGI Phycocosm go/ipr/kog/kegg tables."""
    n = 8
    tx = [f"tx_{i}" for i in range(n)]
    mx = ["mx_1", "mx_2"]
    df = pd.DataFrame({"feature_id": tx + mx})

    def tx_col(values):
        return list(values) + ["Unassigned"] * len(mx)

    # GO accessions are mostly unique per gene (term/gene ratio > 0.5) - must still be detected
    df["tx_goAcc"] = tx_col([f"GO:000000{i}" for i in range(n - 1)] + ["GO:0000001;;GO:0000002"])
    df["tx_goName"] = tx_col([f"go term {i}" for i in range(n - 1)] + ["go term 1;;go term 2"])
    df["tx_gotermType"] = tx_col(["molecular_function", "biological_process"] * (n // 2))
    df["tx_gotermId"] = tx_col([str(9000 + i) for i in range(n)])
    df["tx_iprId"] = tx_col(["IPR000620;;\\N", "\\N"] + [f"IPR00{i:04d}" for i in range(n - 2)])
    df["tx_iprDesc"] = tx_col(["EamA domain;;\\N", "\\N"] + [f"ipr {i}" for i in range(n - 2)])
    df["tx_domainDb"] = tx_col(["HMMPfam;;SUPERFAMILY", "HMMPfam"] * (n // 2))
    df["tx_domainId"] = tx_col(["PF00892;;SSF103481", "PF00001"] + [f"PF1{i:04d}" for i in range(n - 2)])
    df["tx_domainDesc"] = tx_col(["EamA-like transporter family;;\\N", "7tm"] + [f"pf {i}" for i in range(n - 2)])
    df["tx_numHits"] = tx_col(["1", "2"] * (n // 2))
    df["tx_score"] = tx_col(["2.00E-14;;2.48E-12"] + ["1E-5"] * (n - 1))
    df["tx_domainStarts"] = tx_col(["312,;;365,"] * n)
    df["tx_kogid"] = tx_col([f"KOG{1000 + i}" for i in range(n)])
    df["tx_kogdefline"] = tx_col([f"kog def {i}" for i in range(n)])
    df["tx_kogClass"] = tx_col(["RNA processing and modification  ", "Energy production"] * (n // 2))
    df["tx_kogGroup"] = tx_col(["INFORMATION STORAGE AND PROCESSING", "METABOLISM"] * (n // 2))
    df["tx_associatedDiseases"] = tx_col(["Hemolytic anemia; MIM:305900.", "\\N"] * (n // 2))
    df["tx_catalyticActivity"] = tx_col(["A + B = C.", "\\N"] * (n // 2))
    df["tx_cofactors"] = tx_col(["Mg(2+).", "\\N"] * (n // 2))
    df["tx_definition"] = tx_col(["Glucose-6-phosphate 1-dehydrogenase.", "Kinase."] * (n // 2))
    df["tx_transcriptId"] = tx_col([str(i) for i in range(n)])
    # metabolomics measurement / identification columns
    df["mx_mz"] = [np.nan] * n + [118.086, 132.07]
    df["mx_rt"] = [np.nan] * n + [2.5, 3.1]
    df["mx_compound_key"] = [""] * n + ["ONIBWKKTOPOVIA", "ONIBWKKTOPOVIA"]
    df["mx_library_score"] = [np.nan] * n + [0.97, 0.96]
    df["mx_compound_hit"] = ["Unassigned"] * n + ["L-proline", "L-proline"]
    df["mx_compound_hit_rank"] = [np.nan] * n + [1, 2]
    df["mx_superclass"] = ["Unassigned"] * n + ["Organic acids", "Organic acids"]
    return df


def test_phycocosm_types_are_explicit_and_bookkeeping_columns_are_excluded():
    df = _phycocosm_table()
    types = {a.key: a for a in annot.detect_annotation_types(df, ["tx", "mx"])}

    assert set(types) == {"tx_goAcc", "tx_iprId", "tx_domainId", "tx_kogid", "tx_kogClass", "tx_kogGroup",
                          "mx_superclass"}
    assert types["tx_goAcc"].label == "GO term (tx)"
    assert types["tx_goAcc"].name_col == "tx_goName"
    assert types["tx_iprId"].label == "InterPro (tx)" and types["tx_iprId"].name_col == "tx_iprDesc"
    assert types["tx_domainId"].label == "Protein domain (tx)" and types["tx_domainId"].name_col == "tx_domainDesc"
    assert types["tx_kogid"].label == "KOG (tx)" and types["tx_kogid"].name_col == "tx_kogdefline"
    assert types["tx_kogClass"].label == "KOG class (tx)" and types["tx_kogClass"].kind == "label"
    assert all(a.kind == "id_name" and a.dtype_scope == "tx" for k, a in types.items()
               if k in {"tx_goAcc", "tx_iprId", "tx_domainId", "tx_kogid"})
    # public API fields used by the explorer manifest
    assert set(annot.ann_types_summary([types["tx_goAcc"]])[0]) == {
        "key", "label", "id_col", "name_col", "sep", "kind", "dtype_scope"}


def test_jgi_null_token_is_missing_and_names_stay_aligned():
    df = _phycocosm_table()
    types = {a.key: a for a in annot.detect_annotation_types(df, ["tx", "mx"])}
    long = annot.explode_all(df, list(types.values()))

    ipr = long[long["ann_type"] == "tx_iprId"]
    assert set(ipr.loc[ipr["feature_id"] == "tx_0", "term_id"]) == {"IPR000620"}
    assert ipr.loc[ipr["feature_id"] == "tx_0", "term_name"].tolist() == ["EamA domain"]
    assert "tx_1" not in set(ipr["feature_id"])          # '\N' alone = no InterPro term
    assert not long["term_id"].str.lower().eq("\\n").any()

    dom = long[(long["ann_type"] == "tx_domainId") & (long["feature_id"] == "tx_0")].set_index("term_id")
    assert dom.loc["PF00892", "term_name"] == "EamA-like transporter family"
    assert dom.loc["SSF103481", "term_name"] == ""

    go = long[long["ann_type"] == "tx_goAcc"].set_index(["feature_id", "term_id"])["term_name"]
    assert go[("tx_7", "GO:0000002")] == "go term 2"
    assert annot._is_missing("\\N")


def test_comma_separated_ids_are_split_for_explicit_types():
    df = pd.DataFrame({
        "feature_id": ["tx_a", "tx_b", "tx_c"],
        # Phycocosm-style pair with Phytozome-style comma lists in one cell
        "tx_goAcc": ["GO:0005524,GO:0016887", "GO:0005524", "Unassigned"],
        "tx_goName": ["", "ATP binding", "Unassigned"],
        # Phytozome annotation_info single ID columns
        "tx_GO": ["GO:0005524,GO:0016887", "GO:0003677", ""],
        "tx_Pfam": ["PF00004,PF00005", "PF00004", "PF00006"],
        "tx_KOG": ["KOG0001", "KOG0001,KOG0002", ""],
    })
    types = {a.key: a for a in annot.detect_annotation_types(df, ["tx"])}
    assert {"tx_goAcc", "tx_GO", "tx_Pfam", "tx_KOG"} <= set(types)
    assert types["tx_Pfam"].label == "Protein domain (tx)" and types["tx_GO"].label == "GO term (tx)"
    long = annot.explode_all(df, list(types.values()))

    go = long[long["ann_type"] == "tx_goAcc"]
    assert set(go.loc[go["feature_id"] == "tx_a", "term_id"]) == {"GO:0005524", "GO:0016887"}
    # names not aligned in tx_a are filled from another feature's canonical name
    assert go.set_index(["feature_id", "term_id"]).loc[("tx_a", "GO:0005524"), "term_name"] == "ATP binding"
    pf = long[long["ann_type"] == "tx_Pfam"]
    assert set(pf.loc[pf["feature_id"] == "tx_a", "term_id"]) == {"PF00004", "PF00005"}
    kog = long[long["ann_type"] == "tx_KOG"]
    assert set(kog.loc[kog["feature_id"] == "tx_b", "term_id"]) == {"KOG0001", "KOG0002"}


def test_single_go_column_pairs_with_generated_name_column():
    df = pd.DataFrame({
        "feature_id": ["tx_a", "tx_b"],
        "tx_GO": ["GO:0005524;;GO:0016887", "GO:0005524"],
        "tx_GO_name": ["ATP binding;;ATP hydrolysis activity", "ATP binding"],
    })
    types = {a.key: a for a in annot.detect_annotation_types(df, ["tx"])}
    assert set(types) == {"tx_GO"} and types["tx_GO"].name_col == "tx_GO_name"
    assert annot.go_term_columns(df.columns, ["tx"]) == [("tx_GO", "tx_GO_name")]


def test_numeric_and_metabolomics_info_columns_are_never_terms():
    df = _phycocosm_table()
    # object column of numbers and 'Unassigned' (as read back from the CSV) is still numeric
    df["mx_mz"] = df["mx_mz"].map(lambda v: "Unassigned" if pd.isna(v) else str(v))
    keys = {a.key for a in annot.detect_annotation_types(df, ["tx", "mx"])}
    assert not keys & {"mx_mz", "mx_rt", "mx_compound_key", "mx_library_score", "mx_compound_hit",
                       "mx_compound_hit_rank"}


def test_generic_label_rules_still_apply_to_other_columns():
    df = pd.DataFrame({
        "feature_id": [f"mx_{i}" for i in range(6)],
        "mx_npclassifier_class": ["Amino acids"] * 3 + ["Fatty acids"] * 3,     # known label
        "mx_shared_tag": ["a", "a", "a", "b", "b", "b"],                       # shared -> label
        "mx_unique_text": [f"text {i}" for i in range(6)],                     # identifier-like
    })
    keys = {a.key for a in annot.detect_annotation_types(df, ["mx"])}
    assert keys == {"mx_npclassifier_class", "mx_shared_tag"}
