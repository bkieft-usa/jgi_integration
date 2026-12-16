"""Read a run's CSV outputs into clean in-memory tables for bundle building.

Only files on disk are used (no Project/Analysis objects), so the bundle can be built
for any completed run directory, including on a machine other than the one that ran it.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from tools import metadata as md

log = logging.getLogger(__name__)

DATASET_DIR_DEFAULTS = {"tx": "transcriptomics", "mx": "metabolomics", "px": "proteomics"}


def _read_record_table(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    return df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed:")])


def _read_matrix(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, low_memory=False)
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    return df.apply(pd.to_numeric, errors="coerce")


@dataclass
class DatasetData:
    """Per-dataset inputs of the metadata tests (feature IDs prefixed with the dataset name)."""
    name: str
    log_data: pd.DataFrame                    # normalized log2 scale of the integrated features (outlier_filtered_data)
    detected: Optional[pd.DataFrame]          # 1 observed / 0 zero or not detected (same shape as log_data)
    input_state: str                          # raw | prenormalized (input_report.json)
    counts: Optional[pd.DataFrame] = None     # raw tx: filtered counts (voom)
    lib_size: Optional[pd.Series] = None      # raw tx: effective library sizes (voom)

    @property
    def use_voom(self) -> bool:
        return self.counts is not None and self.lib_size is not None


@dataclass
class RunData:
    analysis_dir: str
    dataset_names: List[str]
    pairing: str
    z_all: pd.DataFrame              # integrated z-scores, all features x columns
    z_selected: pd.DataFrame         # features used for grouping x columns
    metadata: pd.DataFrame           # aligned to matrix columns
    sample_metadata: pd.DataFrame    # one row per sample (unique_group), for per-dataset log data
    datasets: Dict[str, DatasetData]  # dataset -> log-scale data and test inputs
    annotations: pd.DataFrame        # feature_annotation_table (feature_id column)
    groups: pd.Series                # feature_id -> group label (selected/grouped features)
    edges: pd.DataFrame              # source, target, weight (may be empty)
    structure_dir: Optional[str] = None
    sources: Dict[str, float] = field(default_factory=dict)
    latent: Optional["LatentFactorData"] = None
    mx_network: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=MX_NETWORK_COLUMNS))
    gene_coords: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=GENE_COORD_COLUMNS))
    n_raw: Dict[str, int] = field(default_factory=dict)   # dataset -> features in raw_data.csv (before any filter)


@dataclass
class LatentFactorData:
    """Outputs of the ``latent_factors`` stage (MOFA+)."""
    info: dict                                   # training.json
    factors: Optional[pd.DataFrame] = None       # samples x factors
    weights: Dict[str, pd.DataFrame] = field(default_factory=dict)   # data type -> features x factors
    variance: Optional[pd.DataFrame] = None      # factors x (data types, factor_class, stability)

    @property
    def skipped(self) -> Optional[str]:
        return self.info.get("skipped")


LATENT_DIR = "latent_factors"
ANALYSIS_SOURCES = ["integrated_data.csv", "integrated_data_selected.csv", "integrated_metadata.csv",
                    "feature_annotation_table.csv", "feature_network_node_table.csv",
                    "feature_network_edge_table.csv", f"{LATENT_DIR}/training.json",
                    f"{LATENT_DIR}/factors.csv", f"{LATENT_DIR}/variance_explained.csv"]
DATASET_SOURCES = ["raw_data.csv", "outlier_filtered_data.csv", "detected_mask.csv", "input_report.json",
                   "filtered_data.csv", "effective_library_size.csv", "molecular_network.csv", "gene_coordinates.csv"]
MX_NETWORK_COLUMNS = ["source", "target", "cosine"]
GENE_COORD_COLUMNS = ["feature_id", "gene_id", "seqid", "start", "end", "strand", "product", "name"]


def dataset_dir_name(ds: str, datasets_config: Optional[dict]) -> str:
    return ((datasets_config or {}).get(ds) or {}).get("dataset_dir") or DATASET_DIR_DEFAULTS.get(ds, ds)


def source_files(analysis_dir: str, dataset_names: Optional[List[str]] = None,
                 datasets_config: Optional[dict] = None) -> List[str]:
    """Run outputs the bundle is built from (the bundle is stale when any is newer)."""
    out = [os.path.join(analysis_dir, n) for n in ANALYSIS_SOURCES]
    out += [os.path.join(analysis_dir, LATENT_DIR, f"weights_{ds}.csv") for ds in dataset_names or []]
    proc_dir = os.path.dirname(os.path.abspath(analysis_dir))
    for ds in dataset_names or []:
        out += [os.path.join(proc_dir, dataset_dir_name(ds, datasets_config), n) for n in DATASET_SOURCES]
    return out


def load_latent_factors(analysis_dir: str) -> Optional[LatentFactorData]:
    """The ``latent_factors`` stage outputs, or None when the stage has not run."""
    d = os.path.join(analysis_dir, LATENT_DIR)
    info = read_json(os.path.join(d, "training.json"))
    if info is None:
        return None
    out = LatentFactorData(info)
    if out.skipped:
        return out
    out.factors = _read_matrix(os.path.join(d, "factors.csv"))
    out.variance = pd.read_csv(os.path.join(d, "variance_explained.csv"), index_col=0)
    for name in sorted(os.listdir(d)):
        if name.startswith("weights_") and name.endswith(".csv"):
            out.weights[name[len("weights_"):-len(".csv")]] = _read_matrix(os.path.join(d, name))
    return out


def _prefixed(df: pd.DataFrame, ds: str) -> pd.DataFrame:
    df.index = [i if i.startswith(f"{ds}_") else f"{ds}_{i}" for i in df.index]
    return df


def load_dataset(proc_dir: str, ds: str, datasets_config: Optional[dict] = None) -> Optional[DatasetData]:
    d = os.path.join(proc_dir, dataset_dir_name(ds, datasets_config))
    path = os.path.join(d, "outlier_filtered_data.csv")
    if not os.path.exists(path):
        log.warning(f"No log-scale data for '{ds}' at {path}; its features get no metadata tests.")
        return None
    log_data = _prefixed(_read_matrix(path), ds)
    detected = None
    if os.path.exists(os.path.join(d, "detected_mask.csv")):
        detected = _prefixed(_read_matrix(os.path.join(d, "detected_mask.csv")), ds)
        detected = detected.reindex(index=log_data.index, columns=log_data.columns)
    report = read_json(os.path.join(d, "input_report.json"), {}) or {}
    state = str(report.get("input_state", "prenormalized"))
    counts = lib = None
    lib_path = os.path.join(d, "effective_library_size.csv")
    if state == "raw" and os.path.exists(lib_path):  # raw tx counts: voom
        counts = _prefixed(_read_matrix(os.path.join(d, "filtered_data.csv")), ds)
        counts = counts.reindex(index=log_data.index, columns=log_data.columns)
        lib_df = pd.read_csv(lib_path)
        lib = pd.Series(lib_df["effective_library_size"].to_numpy(float), index=lib_df["sample"].astype(str))
        lib = lib.reindex(log_data.columns)
        if counts.isna().any().any() or lib.isna().any():
            raise ValueError(f"'{ds}': filtered_data.csv / effective_library_size.csv do not match "
                             "outlier_filtered_data.csv; rerun the normalize stage.")
    return DatasetData(ds, log_data, detected, state, counts, lib)


def raw_feature_count(proc_dir: str, ds: str, datasets_config: Optional[dict] = None) -> int:
    """Features in the dataset's ``raw_data.csv``: the input table before linking, the presence/magnitude
    filters and the replicate outlier filter."""
    path = os.path.join(proc_dir, dataset_dir_name(ds, datasets_config), "raw_data.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"'{ds}': no raw_data.csv at {path}; rerun the pipeline from the 'link' stage.")
    return int(len(pd.read_csv(path, usecols=[0], low_memory=False)))


def load_context(proc_dir: str, dataset_names: List[str], datasets_config: Optional[dict] = None
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Molecular-network edges of the mx datasets (``molecular_network.csv``) and genome coordinates of
    the tx/px genes (``gene_coordinates.csv``); empty when a run has none."""
    nets, coords = [], []
    for ds in dataset_names:
        d = os.path.join(proc_dir, dataset_dir_name(ds, datasets_config))
        net_path, coord_path = os.path.join(d, "molecular_network.csv"), os.path.join(d, "gene_coordinates.csv")
        if os.path.exists(net_path):
            e = pd.read_csv(net_path)
            if len(e):
                nets.append(e[MX_NETWORK_COLUMNS].astype({"source": str, "target": str, "cosine": float}))
        if os.path.exists(coord_path):
            g = pd.read_csv(coord_path, dtype={"seqid": str, "gene_id": str, "strand": str})
            if len(g):
                g = g.rename(columns={g.columns[0]: "feature_id"})
                g["feature_id"] = [f if f.startswith(f"{ds}_") else f"{ds}_{f}" for f in g["feature_id"].astype(str)]
                coords.append(g[GENE_COORD_COLUMNS].astype({"start": "int64", "end": "int64"}))
    net = pd.concat(nets, ignore_index=True) if nets else pd.DataFrame(columns=MX_NETWORK_COLUMNS)
    gc = pd.concat(coords, ignore_index=True) if coords else pd.DataFrame(columns=GENE_COORD_COLUMNS)
    return net, gc


def infer_dataset_names(z: pd.DataFrame) -> List[str]:
    return sorted({str(i).split("_", 1)[0] for i in z.index})


def load_run(analysis_dir: str, dataset_names: Optional[List[str]] = None,
             datasets_config: Optional[dict] = None, pairing: Optional[str] = None) -> RunData:
    a = analysis_dir
    need = ["integrated_data_selected.csv", "integrated_metadata.csv", "feature_annotation_table.csv",
            "feature_network_node_table.csv"]
    missing = [n for n in need if not os.path.exists(os.path.join(a, n))]
    if missing:
        raise FileNotFoundError(f"Run is incomplete; missing {missing} in {a}. Run the pipeline through "
                                "the 'group_features' stage first.")
    z_sel = _read_matrix(os.path.join(a, "integrated_data_selected.csv"))
    z_all_path = os.path.join(a, "integrated_data.csv")
    z_all = _read_matrix(z_all_path) if os.path.exists(z_all_path) else z_sel
    dataset_names = list(dataset_names or infer_dataset_names(z_all))

    raw_meta = _read_record_table(os.path.join(a, "integrated_metadata.csv"))
    if pairing is None:
        pairing = "paired" if set(z_all.columns) <= set(raw_meta.get("unique_group", pd.Series()).astype(str)) \
            else "unpaired"
    metadata = md.align_metadata(raw_meta, z_all.columns, pairing)
    sample_meta = md.align_metadata(raw_meta, None, "paired")

    ann = _read_record_table(os.path.join(a, "feature_annotation_table.csv"))
    if "feature_id" not in ann.columns:
        ann = ann.rename(columns={ann.columns[0]: "feature_id"})
    ann["feature_id"] = ann["feature_id"].astype(str)

    nodes = pd.read_csv(os.path.join(a, "feature_network_node_table.csv"), usecols=lambda c: c in ("node_id", "group"),
                        low_memory=False)
    groups = nodes.set_index(nodes["node_id"].astype(str))["group"].astype(str)
    groups.index.name = "feature_id"

    edge_path = os.path.join(a, "feature_network_edge_table.csv")
    edges = pd.DataFrame(columns=["source", "target", "weight"])
    if os.path.exists(edge_path):
        e = _read_record_table(edge_path)
        if {"source", "target"} <= set(e.columns) and len(e):
            edges = e[["source", "target"] + (["weight"] if "weight" in e.columns else [])].copy()
            if "weight" not in edges:
                edges["weight"] = 1.0
            key = edges[["source", "target"]].astype(str).apply(lambda r: tuple(sorted(r)), axis=1)
            edges = edges.loc[~key.duplicated()].reset_index(drop=True)

    proc_dir = os.path.dirname(os.path.abspath(a))
    datasets = {}
    for ds in dataset_names:
        data = load_dataset(proc_dir, ds, datasets_config)
        if data is not None:
            integrated = z_all.index[z_all.index.str.startswith(f"{ds}_")]
            if not data.log_data.index.sort_values().equals(integrated.sort_values()):
                raise ValueError(f"'{ds}': outlier_filtered_data.csv and integrated_data.csv hold different features; "
                                 "rerun the pipeline from the 'scale' stage.")
            datasets[ds] = data
    n_raw = {ds: raw_feature_count(proc_dir, ds, datasets_config) for ds in datasets}

    structure_dir = os.path.join(a, "grouping_structure")
    sources = {os.path.relpath(p, proc_dir): os.path.getmtime(p)
               for p in source_files(a, dataset_names, datasets_config) if os.path.exists(p)}
    mx_network, gene_coords = load_context(proc_dir, dataset_names, datasets_config)
    return RunData(a, dataset_names, pairing, z_all, z_sel, metadata, sample_meta, datasets, ann, groups, edges,
                   structure_dir if os.path.isdir(structure_dir) else None, sources, load_latent_factors(a),
                   mx_network, gene_coords, n_raw)


def read_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as fh:
        return json.load(fh)
