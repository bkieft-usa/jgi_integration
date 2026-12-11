"""GFF genome coordinates (tx/px genome context) and the annotation-ID bridge.

When ``gff_quant_id`` differs from ``gff_annot_id`` (Chlamydomonas: ID / proteinId; rice:
Parent / pacid) the annotation table must be keyed by the quantification ID, the key of the data.
"""
import numpy as np
import pandas as pd
import pytest

from tools import helpers as hlp

CHLAMY_GFF = (
    "##gff-version 3\n"
    "scaf_1\tprediction\tgene\t26076\t44271\t0\t-\t.\tID=gene_1;Name=jgi.p|x|16019;"
    "product_name=Malic enzyme%2C NAD binding;proteinId=16019\n"
    "scaf_1\tprediction\tmRNA\t26076\t44271\t0\t-\t.\tID=mRNA_1;Parent=gene_1;proteinId=16019\n"
    "scaf_1\tprediction\tgene\t44750\t45100\t0\t+\t.\tID=gene_2;product_name=hypothetical protein;proteinId=16020\n"
    "scaf_2\tprediction\tgene\t50\t400\t0\t+\t.\tID=gene_3;proteinId=16021\n"
)
# rice-like: two isoforms (two pacids) of one gene (Parent), on a chromosome longer than float32 resolves
RICE_GFF = (
    "Chr1\tphytozome\tmRNA\t40000001\t40009000\t.\t+\t.\tID=LOC1.1;pacid=111;Parent=LOC1\n"
    "Chr1\tphytozome\tmRNA\t40000005\t40012001\t.\t+\t.\tID=LOC1.2;pacid=112;Parent=LOC1\n"
    "Chr1\tphytozome\tmRNA\t40020000\t40021000\t.\t-\t.\tID=LOC2.1;pacid=113;Parent=LOC2\n"
)


def test_read_gff_type_filter_and_one_file_rule(tmp_path, caplog):
    assert hlp.read_gff(str(tmp_path), "gene").empty                      # no GFF: empty, with a warning
    (tmp_path / "genes.gff3").write_text(CHLAMY_GFF)
    assert len(hlp.read_gff(str(tmp_path), "gene")) == 3
    gff = hlp.read_gff(str(tmp_path))
    assert len(gff) == 4 and list(gff.columns) == hlp.GFF_COLUMNS
    (tmp_path / "second.gff3").write_text(CHLAMY_GFF)
    with pytest.raises(ValueError, match="Several"):
        hlp.read_gff(str(tmp_path), "gene")


def test_gff_attribute_is_url_decoded():
    attrs = pd.Series(["ID=a;product_name=Malic enzyme%2C NAD binding", "ID=b", "Name=x; ID=c"])
    assert hlp.gff_attribute(attrs, "product_name").iloc[0] == "Malic enzyme, NAD binding"
    assert pd.isna(hlp.gff_attribute(attrs, "product_name").iloc[1])
    assert hlp.gff_attribute(attrs, "ID").tolist() == ["a", "b", "c"]


def test_gene_coordinates_one_row_per_gene_with_names(tmp_path):
    (tmp_path / "genes.gff3").write_text(CHLAMY_GFF)
    gff = hlp.read_gff(str(tmp_path), "gene")
    ann = pd.DataFrame({"kogdefline": ["Unassigned", "", "Pyruvate kinase"]},
                       index=pd.Index(["tx_gene_1", "tx_gene_2", "tx_gene_3"]))
    gc = hlp.gene_coordinates(gff, "ID", "tx", ann)
    assert gc.index.tolist() == ["tx_gene_1", "tx_gene_2", "tx_gene_3"] and gc.index.name == "feature_id"
    assert list(gc.columns) == hlp.GENE_COORDINATE_COLUMNS
    assert gc.loc["tx_gene_1", "product"] == "Malic enzyme, NAD binding"
    assert gc.loc["tx_gene_1", "name"] == "Malic enzyme, NAD binding"      # no table name: the GFF product
    assert pd.isna(gc.loc["tx_gene_2", "product"]) and pd.isna(gc.loc["tx_gene_2", "name"])  # placeholder
    assert gc.loc["tx_gene_3", "name"] == "Pyruvate kinase"                  # the annotation table first
    assert gc.loc["tx_gene_1", "strand"] == "-" and gc.loc["tx_gene_1", "seqid"] == "scaf_1"


def test_gene_coordinates_merge_isoforms_and_keep_integer_coordinates(tmp_path):
    (tmp_path / "genes.gff3").write_text(RICE_GFF)
    gc = hlp.gene_coordinates(hlp.read_gff(str(tmp_path), "mRNA"), "Parent", "tx")
    assert gc.index.tolist() == ["tx_LOC1", "tx_LOC2"]
    assert gc.loc["tx_LOC1", "start"] == 40000001 and gc.loc["tx_LOC1", "end"] == 40012001
    assert gc["start"].dtype == np.int64 and gc["end"].dtype == np.int64
    assert hlp.gene_coordinates(pd.DataFrame(columns=hlp.GFF_COLUMNS), "ID", "tx").empty


def _counts(ids):
    return pd.DataFrame({"ID": [f"tx_{i}" for i in ids], "s1": 1, "s2": 2})


def test_annotations_are_keyed_by_the_quantification_id_when_the_ids_differ(tmp_path):
    (tmp_path / "genes.gff3").write_text(CHLAMY_GFF)
    (tmp_path / "kog_annotation_table.tsv").write_text(
        "proteinId\tkogid\tkogdefline\n16019\tKOG1257\tNADP+-dependent malic enzyme\n99999\tKOG0001\torphan\n")
    gff = hlp.read_gff(str(tmp_path), "gene")
    ann = hlp.generate_tx_annotation_table(
        raw_data=_counts(["gene_1", "gene_2", "gene_3"]), raw_data_dir=str(tmp_path), output_dir=str(tmp_path),
        output_filename="annotation_table.csv", gff_quant_id="ID", gff_annot_id="proteinId", ec_number_col="ecNum",
        gff_table=gff)
    assert ann.index.tolist() == ["tx_gene_1"]                    # the unmapped annotation ID is dropped
    assert ann.loc["tx_gene_1", "kogdefline"] == "NADP+-dependent malic enzyme"
    assert str(ann.loc["tx_gene_1", "proteinId"]) == "16019"


def test_annotations_of_several_isoforms_collapse_to_one_gene(tmp_path):
    (tmp_path / "genes.gff3").write_text(RICE_GFF)
    (tmp_path / "kegg_annotation_table.tsv").write_text(
        "#pacId\tKO\tarabi-defline\n111\tK00001\tkinase\n112\tK00002\tkinase\n113\tK00003\tphosphatase\n")
    gff = hlp.read_gff(str(tmp_path), "mRNA")
    ann = hlp.generate_tx_annotation_table(
        raw_data=_counts(["LOC1", "LOC2"]), raw_data_dir=str(tmp_path), output_dir=str(tmp_path),
        output_filename="annotation_table.csv", gff_quant_id="Parent", gff_annot_id="pacid", ec_number_col="EC",
        gff_table=gff)
    assert sorted(ann.index) == ["tx_LOC1", "tx_LOC2"]
    assert ann.loc["tx_LOC1", "KO"] == "K00001;;K00002" and ann.loc["tx_LOC1", "arabi-defline"] == "kinase"
    assert ann.loc["tx_LOC1", "pacid"] == "111;;112"


def test_differing_ids_without_gff_rows_stop_the_run(tmp_path):
    (tmp_path / "kog_annotation_table.tsv").write_text("proteinId\tkogid\n16019\tKOG1257\n")
    with pytest.raises(FileNotFoundError, match="bridge"):
        hlp.generate_tx_annotation_table(
            raw_data=_counts(["gene_1"]), raw_data_dir=str(tmp_path), output_dir=str(tmp_path),
            output_filename="annotation_table.csv", gff_quant_id="ID", gff_annot_id="proteinId",
            ec_number_col="ecNum", gff_table=hlp.read_gff(str(tmp_path), "gene"))
