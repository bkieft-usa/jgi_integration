"""Context for features, unannotated ones above all: molecular families of the GNPS2 molecular
network (mx) and genome neighbourhoods from the GFF (tx/px).

Display only: no test uses these tables, and they add no annotation terms ("annotated" stays
defined by terms).
"""
from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

CONTEXT_EDGE_COLUMNS = ["source", "target", "kind", "cosine", "gene_distance", "bp_gap", "same_strand"]
GENE_COORD_COLUMNS = ["feature_id", "gene_id", "seqid", "start", "end", "strand", "rank", "label", "in_data"]


def _empty_edges() -> pd.DataFrame:
    return pd.DataFrame({"source": pd.Series(dtype=str), "target": pd.Series(dtype=str),
                         "kind": pd.Series(dtype=str), "cosine": pd.Series(dtype=float),
                         "gene_distance": pd.Series(dtype="Int64"), "bp_gap": pd.Series(dtype="Int64"),
                         "same_strand": pd.Series(dtype="boolean")})


def molecular_context(edges: pd.DataFrame, feature_ids: Iterable[str]) -> Tuple[pd.DataFrame, pd.Series]:
    """Molecular-network edges between ``feature_ids`` (undirected, ``kind='molecular'``) and each
    feature's molecular family: the connected components of those edges with at least two
    features, named ``MF1``, ``MF2``, ... from the largest down (missing for features outside
    the network). Families are recomputed here, not taken from GNPS, so that every family is
    connected through features of the analysis."""
    ids = pd.Index(pd.Series(list(feature_ids), dtype=str))
    family = pd.Series(np.nan, index=ids, dtype=object)
    if edges is None or edges.empty:
        return _empty_edges(), family
    e = edges.astype({"source": str, "target": str})
    e = e[e["source"].isin(ids) & e["target"].isin(ids) & (e["source"] != e["target"])]
    a, b = e["source"].to_numpy(), e["target"].to_numpy()
    e = e.assign(source=np.where(a < b, a, b), target=np.where(a < b, b, a))
    e = e.sort_values("cosine", ascending=False).drop_duplicates(["source", "target"])
    if e.empty:
        return _empty_edges(), family
    nodes = pd.Index(sorted(set(e["source"]) | set(e["target"])))
    i, j = nodes.get_indexer(e["source"]), nodes.get_indexer(e["target"])
    graph = coo_matrix((np.ones(len(e)), (i, j)), shape=(len(nodes), len(nodes)))
    _, labels = connected_components(graph, directed=False)
    comp = pd.DataFrame({"node": nodes, "comp": labels})
    stats = comp.groupby("comp")["node"].agg(["size", "min"]).sort_values(["size", "min"], ascending=[False, True])
    names = {c: f"MF{k + 1}" for k, c in enumerate(stats.index)}
    family.loc[nodes] = comp["comp"].map(names).to_numpy()
    n = len(e)
    out = pd.DataFrame({"source": e["source"].to_numpy(), "target": e["target"].to_numpy(), "kind": "molecular",
                        "cosine": e["cosine"].to_numpy(dtype=float),
                        "gene_distance": pd.array([pd.NA] * n, dtype="Int64"),
                        "bp_gap": pd.array([pd.NA] * n, dtype="Int64"),
                        "same_strand": pd.array([pd.NA] * n, dtype="boolean")})
    return out.sort_values(["source", "target"]).reset_index(drop=True), family


def gene_positions(coords: pd.DataFrame, feature_ids: Iterable[str]) -> pd.DataFrame:
    """Every GFF gene with its position (``rank``: 0, 1, ... along its sequence by start, then end;
    genes at identical coordinates, e.g. a tx and a px feature of one gene, share a rank), its
    ``label`` (``name``, else the gene ID) and ``in_data`` (an integrated feature)."""
    if coords is None or coords.empty:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in GENE_COORD_COLUMNS})
    c = coords.sort_values(["seqid", "start", "end", "feature_id"]).reset_index(drop=True)
    pos = c["seqid"].astype(str) + ":" + c["start"].astype(str) + "-" + c["end"].astype(str)
    c["rank"] = (pos != pos.shift()).groupby(c["seqid"]).cumsum().astype("int64") - 1
    name = c["name"].astype(object).where(c["name"].notna() & (c["name"].astype(str).str.strip() != ""))
    c["label"] = name.fillna(c["gene_id"].astype(str))
    c["in_data"] = c["feature_id"].isin(set(feature_ids))
    return c[GENE_COORD_COLUMNS]


def genomic_context(positions: pd.DataFrame, window: int) -> pd.DataFrame:
    """Pairs of integrated features (``positions.in_data``) at most ``window`` genes apart on the same
    sequence, counting every GFF gene in between (``kind='genomic'``): ``gene_distance`` (genes
    apart; 0 = the same gene), ``bp_gap`` (bases between them; negative when they overlap) and
    ``same_strand``."""
    d = positions[positions["in_data"].astype(bool)] if len(positions) else positions
    if d.empty or window < 0:
        return _empty_edges()
    d = d[["feature_id", "seqid", "rank", "start", "end", "strand"]]
    frames = []
    for k in range(int(window) + 1):
        right = d.assign(rank=d["rank"] - k)
        pairs = d.merge(right, on=["seqid", "rank"], suffixes=("_a", "_b"))
        if k == 0:
            pairs = pairs[pairs["feature_id_a"] < pairs["feature_id_b"]]
        if pairs.empty:
            continue
        gap = np.where(k == 0, 0, pairs["start_b"].to_numpy() - pairs["end_a"].to_numpy() - 1)
        a, b = pairs["feature_id_a"].to_numpy(), pairs["feature_id_b"].to_numpy()
        frames.append(pd.DataFrame({
            "source": np.where(a < b, a, b), "target": np.where(a < b, b, a), "kind": "genomic",
            "cosine": np.nan, "gene_distance": k, "bp_gap": gap,
            "same_strand": pairs["strand_a"].to_numpy() == pairs["strand_b"].to_numpy(),
        }))
    if not frames:
        return _empty_edges()
    out = pd.concat(frames, ignore_index=True).drop_duplicates(["source", "target"])
    return out.sort_values(["source", "target"]).reset_index(drop=True).astype(_empty_edges().dtypes.to_dict())


def locus_text(positions: pd.DataFrame) -> pd.Series:
    """``seqid:start–end (strand)`` per gene feature, indexed by feature ID."""
    if positions is None or positions.empty:
        return pd.Series(dtype=object)
    return pd.Series([f"{s}:{a:,}–{b:,} ({t})" for s, a, b, t in
                      positions[["seqid", "start", "end", "strand"]].itertuples(index=False)],
                     index=positions["feature_id"].to_numpy())
