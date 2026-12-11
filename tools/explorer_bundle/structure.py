"""How the groups were formed, for methods that are not networks.

* ``hierarchical_dendrogram`` - the clustering's own linkage, truncated at the group
  level (faithful). Falls back to a dendrogram of group centroids (approximation,
  flagged) when the run predates saving the linkage.
* ``wgcna_dendrogram`` - WGCNA's tree (average linkage on 1 - TOM), truncated the same way;
  modules merged after the cut show on each of their branches.
* ``hdbscan_tree`` - the HDBSCAN condensed cluster tree (faithful); recomputed and
  verified against the saved labels when the run predates saving it.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import contextmanager
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage

from tools.metadata import is_noise_label

log = logging.getLogger(__name__)


@contextmanager
def deep_recursion(n_leaves: int):
    """scipy's ``dendrogram`` recurses once per tree level, and a chained tree of ``n_leaves`` leaves can be
    that many levels deep: raise the recursion limit for the call."""
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, 4 * n_leaves + 1000))
    try:
        yield
    finally:
        sys.setrecursionlimit(limit)


def _saved_linkage(structure_dir: Optional[str], name: str) -> Optional[Tuple[np.ndarray, pd.Series, dict]]:
    """``(Z, leaf_ids, meta)`` saved by ``save_grouping_structure``, or ``None`` if the run has none."""
    path = os.path.join(structure_dir or "", f"{name}.csv")
    if not (structure_dir and os.path.exists(path)):
        return None
    Z = pd.read_csv(path).to_numpy(dtype=float)
    leaf_ids = pd.read_csv(os.path.join(structure_dir, f"{name}_leaf_ids.csv"))["feature_id"].astype(str)
    with open(os.path.join(structure_dir, f"{name}.json")) as fh:
        meta = json.load(fh)
    return Z, leaf_ids, meta


MIXED = ""  # a branch holding features of more than one group


def group_dendrogram(Z: np.ndarray, leaf_ids: pd.Series, groups: pd.Series) -> Optional[Dict]:
    """The dendrogram ``Z`` of features, truncated so each leaf is a largest branch whose assigned features
    all share one group: the merges above those branches, with their heights, are what is drawn.

    A group cut from the tree is one branch, so it is one leaf. A group formed by merging branches after
    the cut (WGCNA) is a leaf on each of its branches. Unassigned features (grey, noise) belong to no group,
    so they are left out of the drawing: a branch of only unassigned features is dropped, and one that joins
    a group's branch does not split it. ``leaf_sizes`` count the group's features on each leaf. ``None`` when
    fewer than two leaves remain (one group spans the whole tree).
    """
    n = len(leaf_ids)
    g = groups.reindex(leaf_ids.to_numpy())
    label = [None if pd.isna(v) or is_noise_label(v) else str(v) for v in g]   # None: unassigned
    size = [int(lab is not None) for lab in label]
    for a, b, _, _ in Z:  # bottom-up: a branch is one group's when its assigned features all are
        la, lb = label[int(a)], label[int(b)]
        label.append(lb if la is None else la if lb is None or la == lb else MIXED)
        size.append(size[int(a)] + size[int(b)])
    kids = Z[:, :2].astype(int)
    parent_mixed = np.zeros(len(label), dtype=bool)
    parent_mixed[kids[:, 0]] = parent_mixed[kids[:, 1]] = np.array([lab == MIXED for lab in label[n:]])
    leaves = [i for i, lab in enumerate(label) if lab not in (None, MIXED) and parent_mixed[i]]
    if len(leaves) < 2:
        return None
    L = len(leaves)
    new_id = {node: i for i, node in enumerate(leaves)}
    n_below = [1] * L
    rows = []
    for j, (a, b, height, _) in enumerate(Z):
        if label[n + j] != MIXED:
            continue                      # inside one group's branch, or unassigned features only
        a, b = int(a), int(b)
        if label[a] is None or label[b] is None:   # an unassigned branch joins: nothing to draw
            new_id[n + j] = new_id[b if label[a] is None else a]
            continue
        ia, ib = new_id[a], new_id[b]
        n_below.append(n_below[ia] + n_below[ib])
        rows.append([ia, ib, height, n_below[-1]])
        new_id[n + j] = L + len(rows) - 1
    with deep_recursion(L):
        d = dendrogram(np.array(rows, dtype=float), no_plot=True)
    return {"icoord": d["icoord"], "dcoord": d["dcoord"],
            "leaf_groups": [label[leaves[i]] for i in d["leaves"]],
            "leaf_sizes": [size[leaves[i]] for i in d["leaves"]],
            "n_unassigned": int(sum(lab is None for lab in label[:n]))}


def hierarchical_dendrogram(structure_dir: Optional[str], groups: pd.Series,
                            centroids: pd.DataFrame) -> Optional[Dict]:
    """Group-level dendrogram for plotting: the saved feature linkage truncated at the group level
    (every group is a branch, so the merges above them form a tree of groups)."""
    saved = _saved_linkage(structure_dir, "hierarchical_linkage")
    if saved is not None:
        Z, leaf_ids, meta = saved
        tree = group_dendrogram(Z, leaf_ids, groups)
        if tree is None:
            return None
        return {"kind": "dendrogram", "label": "Clustering tree (dendrogram)", "approximate": False,
                "note": f"Clustering linkage ({meta.get('linkage_method')} linkage, {meta.get('distance_metric')} "
                        f"distance) truncated at the group level; cut height {meta.get('height_cutoff')}.",
                "cut_height": meta.get("height_cutoff"), **tree}
    # Approximation: linkage of group centroid profiles
    real = centroids.loc[[c for c in centroids.index if not is_noise_label(c)]]
    if len(real) < 3:
        return None
    Zc = linkage(np.nan_to_num(real.to_numpy(dtype=float)), method="average", metric="correlation")
    d = dendrogram(Zc, no_plot=True, labels=real.index.tolist())
    sizes = groups.value_counts()
    return {"kind": "dendrogram", "label": "Clustering tree (dendrogram) — approximate", "approximate": True,
            "note": "Approximation: average-linkage dendrogram of group centroid profiles (correlation distance). "
                    "The run did not save the clustering's own linkage; re-run grouping to get the exact tree.",
            "cut_height": None, "icoord": d["icoord"], "dcoord": d["dcoord"], "leaf_groups": d["ivl"],
            "leaf_sizes": [int(sizes.get(g, 0)) for g in d["ivl"]]}


def wgcna_dendrogram(structure_dir: Optional[str], groups: pd.Series) -> Optional[Dict]:
    """WGCNA's dendrogram (average linkage on 1 - topological overlap), truncated where each branch
    belongs to one module. ``None`` when the run did not save it."""
    saved = _saved_linkage(structure_dir, "wgcna_linkage")
    if saved is None:
        return None
    Z, leaf_ids, meta = saved
    tree = group_dendrogram(Z, leaf_ids, groups)
    if tree is None:
        return None
    h = meta.get("height_cutoff")
    merge = meta.get("merge_cut_height")
    note = ("WGCNA dendrogram (average linkage on 1 − topological overlap), drawn down to the branches that hold "
            "one module. "
            + (f"The tree was cut at height {h:.3f}; " if h is not None else "No cut height gave a module; ")
            + f"branches with fewer than {meta.get('min_module_size')} features were left unassigned (grey)"
            + (f", and modules whose eigengenes correlate above {1 - merge:.2f} were merged (a module merged from "
               "branches that are apart in the tree appears on each of them)." if merge is not None and merge < 1
               else ".")
            + (f" The {tree['n_unassigned']:,} unassigned features are not drawn." if tree["n_unassigned"] else ""))
    return {"kind": "dendrogram", "label": "Clustering tree (WGCNA dendrogram)", "approximate": False,
            "note": note, "cut_height": h, **tree}


def _condensed_to_clusters(tree: pd.DataFrame, n_points: int, selected, groups_by_label: Dict[int, str]) -> pd.DataFrame:
    clusters = tree[tree["child_size"] > 1].copy()
    root = n_points
    rows = [{"node": root, "parent": "", "lambda_birth": 0.0, "size": n_points}]
    for r in clusters.itertuples():
        rows.append({"node": int(r.child), "parent": int(r.parent), "lambda_birth": float(r.lambda_val),
                     "size": int(r.child_size)})
    df = pd.DataFrame(rows)
    sel = {int(c): groups_by_label.get(i, f"group_{i + 1}") for i, c in enumerate(selected)}
    df["selected"] = df["node"].isin(sel)
    df["group"] = df["node"].map(sel).fillna("")
    # stability = sum over points/sub-clusters leaving the cluster of (lambda_leave - lambda_birth) * size
    births = df.set_index("node")["lambda_birth"]
    leave = tree.assign(b=tree["parent"].map(births))
    leave["contrib"] = (leave["lambda_val"] - leave["b"]).clip(lower=0) * leave["child_size"]
    df["stability"] = df["node"].map(leave.groupby("parent")["contrib"].sum()).fillna(0.0)
    return df


def hdbscan_tree(structure_dir: Optional[str], groups: pd.Series, z_selected: pd.DataFrame,
                 params: Optional[dict]) -> Optional[Dict]:
    """HDBSCAN condensed cluster tree (clusters only) with selected clusters marked."""
    path = os.path.join(structure_dir or "", "hdbscan_condensed_tree.csv")
    if structure_dir and os.path.exists(path):
        tree = pd.read_csv(path)
        leaf_ids = pd.read_csv(os.path.join(structure_dir, "hdbscan_condensed_tree_leaf_ids.csv"))["feature_id"]
        meta = json.load(open(os.path.join(structure_dir, "hdbscan_condensed_tree.json")))
        selected = meta.get("selected_clusters", [])
        df = _condensed_to_clusters(tree, len(leaf_ids), selected, {})
        return {"kind": "hdbscan_tree", "approximate": False, "note": "HDBSCAN condensed cluster tree.",
                "clusters": df.to_dict(orient="list")}
    if not params:
        return None
    try:
        import hdbscan
        from scipy.spatial.distance import pdist, squareform
    except ImportError:
        return None
    # Same rows and order as the pipeline's fit (HDBSCAN tie-breaking depends on row order)
    X = z_selected[z_selected.index.isin(groups.index)]
    X = X.loc[~X.isna().all(axis=1)].fillna(0)
    if len(X) > 15000:
        log.info("Skipping HDBSCAN tree recomputation (more than 15000 features).")
        return None
    metric = params.get("metric", "euclidean")
    data, hmetric = (squareform(pdist(X.values, metric="correlation")), "precomputed") if metric == "correlation" \
        else (X.values, metric)
    cl = hdbscan.HDBSCAN(metric=hmetric, min_cluster_size=params.get("min_cluster_size", 5),
                         min_samples=params.get("min_samples", 3))
    labels = cl.fit_predict(data)
    saved = groups.reindex(X.index).astype(str).to_numpy()
    from sklearn.metrics import adjusted_rand_score
    if adjusted_rand_score(saved, labels) < 0.999:
        log.warning("Recomputed HDBSCAN partition differs from the saved groups; condensed tree omitted.")
        return None
    # recomputed label -> saved group name (identical partitions, possibly renumbered)
    names = pd.crosstab(labels, saved).idxmax(axis=1).to_dict()
    df = _condensed_to_clusters(cl.condensed_tree_.to_pandas(), len(X), cl.condensed_tree_._select_clusters(),
                                {i: names.get(i, f"group_{i + 1}") for i in range(labels.max() + 1)})
    return {"kind": "hdbscan_tree", "approximate": False,
            "note": "HDBSCAN condensed cluster tree (recomputed from the saved data and parameters; labels verified "
                    "identical to the run).", "clusters": df.to_dict(orient="list")}


def sample_similarity(z: pd.DataFrame) -> pd.DataFrame:
    """Sample x sample Pearson correlation, rows/columns in average-linkage leaf order."""
    X = np.nan_to_num(z.to_numpy(dtype=float)).T
    R = np.corrcoef(X)
    if len(R) > 2:
        order = dendrogram(linkage(X, method="average", metric="correlation"), no_plot=True)["leaves"]
    else:
        order = list(range(len(R)))
    cols = z.columns.to_numpy()[order]
    return pd.DataFrame(R[np.ix_(order, order)], index=cols, columns=cols)
