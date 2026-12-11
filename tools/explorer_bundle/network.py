"""The feature network behind the Data-Driven Groupings view.

* For network-based grouping methods the network is the run's own: the correlation network of
  ``network_modules`` or the k-NN graph of ``leiden_knn``, the edges that defined the groups.
* For other methods (hierarchical clustering, HDBSCAN, ...) there are no edges, so each
  grouped feature is linked to its ``k`` most correlated grouped features (a k-nearest-
  neighbour graph on Pearson correlation of integrated z-scores). This is derived for display;
  it is not how those groups were formed.
"""
from __future__ import annotations

import random
from typing import Iterable

import numpy as np
import pandas as pd


EDGE_COLUMNS = ["source", "target", "weight"]


# ---- network ------------------------------------------------------------------------------

def knn_edges(z: pd.DataFrame, k: int = 5, block: int = 2000) -> pd.DataFrame:
    """Undirected k-nearest-neighbour edges by Pearson correlation of the rows of ``z``.

    An edge joins two features when either is among the other's ``k`` most correlated
    (positive correlation only). ``weight`` is the correlation.
    """
    ids = z.index.astype(str).to_numpy()
    X = np.nan_to_num(z.to_numpy(dtype=np.float32))
    X = X - X.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = np.divide(X, norms, out=np.zeros_like(X), where=norms > 0)
    n = len(ids)
    k = min(k, n - 1)
    if k < 1:
        return pd.DataFrame(columns=EDGE_COLUMNS)
    src, dst, w = [], [], []
    for start in range(0, n, block):
        R = X[start:start + block] @ X.T
        rows = np.arange(R.shape[0])
        R[rows, start + rows] = -np.inf                       # no self-edges
        nn = np.argpartition(-R, k, axis=1)[:, :k]
        r = R[rows[:, None], nn]
        keep = r > 0
        src.append(np.repeat(start + rows, k)[keep.ravel()])
        dst.append(nn.ravel()[keep.ravel()])
        w.append(r.ravel()[keep.ravel()])
    src, dst, w = np.concatenate(src), np.concatenate(dst), np.concatenate(w)
    a, b = np.minimum(src, dst), np.maximum(src, dst)
    df = pd.DataFrame({"a": a, "b": b, "weight": w}).drop_duplicates(["a", "b"])
    return pd.DataFrame({"source": ids[df["a"]], "target": ids[df["b"]], "weight": df["weight"].to_numpy()})


def layout(nodes: Iterable[str], edges: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """2-D positions for every node: a force-directed layout (Fruchterman-Reingold) of each
    connected component, components packed in rows from largest to smallest."""
    import igraph as ig

    nodes = pd.Index(pd.unique(np.asarray(list(nodes), dtype=object)).astype(str))
    if len(nodes) == 0:
        return pd.DataFrame(columns=["x", "y"])
    e = edges[edges["source"].isin(nodes) & edges["target"].isin(nodes)] if len(edges) else edges
    g = ig.Graph(n=len(nodes), edges=list(zip(nodes.get_indexer(e["source"]), nodes.get_indexer(e["target"])))
                 if len(e) else [])
    weights = np.abs(e["weight"].to_numpy(dtype=float)) if len(e) else None
    random.seed(seed)  # igraph draws from Python's RNG: fixed seed -> reproducible layout
    comps = sorted(g.connected_components(), key=len, reverse=True)
    pos = np.zeros((len(nodes), 2))
    placed = []
    for comp in comps:
        if len(comp) == 1:
            xy = np.zeros((1, 2))
        elif len(comp) == 2:
            xy = np.array([[-0.5, 0.0], [0.5, 0.0]])
        else:
            sub = g.induced_subgraph(comp)
            ew = None
            if weights is not None and sub.ecount():
                eid = g.get_eids([(comp[a], comp[b]) for a, b in sub.get_edgelist()])
                ew = weights[eid]
            xy = np.asarray(sub.layout_fruchterman_reingold(weights=ew, niter=500, grid=len(comp) > 1000).coords)
            xy = xy - np.median(xy, axis=0)
            r = np.linalg.norm(xy, axis=1)
            # robust scale: a few far-out nodes must not shrink a dense component to a dot
            span = float(np.quantile(r, 0.9)) or float(r.max()) or 1.0
            xy = xy / span * np.sqrt(len(comp))          # area proportional to component size
            xy = np.clip(xy, -3 * np.sqrt(len(comp)), 3 * np.sqrt(len(comp)))
            xy = _spread(xy, seed=seed)
        placed.append((comp, xy))
    # shelf packing: fill rows left to right, row width ~ sqrt(total area)
    total = sum(max(np.ptp(xy[:, 0]), 1) * max(np.ptp(xy[:, 1]), 1) for _, xy in placed)
    row_width = max(np.sqrt(total) * 1.6, 4.0)
    x_cursor, y_cursor, row_h, gap = 0.0, 0.0, 0.0, 1.5
    for comp, xy in placed:
        w = max(np.ptp(xy[:, 0]), 1.0)
        h = max(np.ptp(xy[:, 1]), 1.0)
        if x_cursor > 0 and x_cursor + w > row_width:
            x_cursor, y_cursor, row_h = 0.0, y_cursor - row_h - gap, 0.0
        pos[comp] = xy - xy.min(axis=0) + np.array([x_cursor, y_cursor - h])
        x_cursor += w + gap
        row_h = max(row_h, h)
    return pd.DataFrame(pos, index=nodes, columns=["x", "y"])


def grouped_layout(groups: pd.Series, edges: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Two-level ("group-in-a-box") layout for a network whose groups came from clustering.

    Each group is laid out on its own (its within-group edges, via :func:`layout`) inside a
    disc whose area is proportional to its size; the discs are placed by a force-directed
    layout of the group-level graph (edge weight = number of edges between two groups) and
    pushed apart until they no longer overlap. Groups are therefore always distinct clusters,
    and related groups sit near each other.
    """
    import igraph as ig

    groups = groups.astype(str)
    names = pd.Index(pd.unique(groups.to_numpy()))
    e = edges[edges["source"].isin(groups.index) & edges["target"].isin(groups.index)]
    gs, gt = groups.reindex(e["source"]).to_numpy(), groups.reindex(e["target"]).to_numpy()
    within = gs == gt
    # group-level graph
    between = pd.DataFrame({"a": np.minimum(names.get_indexer(gs[~within]), names.get_indexer(gt[~within])),
                            "b": np.maximum(names.get_indexer(gs[~within]), names.get_indexer(gt[~within]))})
    counts = between.value_counts().reset_index(name="n") if len(between) else pd.DataFrame(columns=["a", "b", "n"])
    G = ig.Graph(n=len(names), edges=list(zip(counts["a"], counts["b"])))
    random.seed(seed)
    centers = np.asarray(G.layout_fruchterman_reingold(weights=counts["n"].to_numpy(dtype=float) if len(counts) else None,
                                                       niter=1000).coords) if len(names) > 1 else np.zeros((1, 2))
    size = groups.value_counts().reindex(names).to_numpy(dtype=float)
    radius = np.sqrt(size) * 1.1 + 1.0
    centers = centers - np.median(centers, axis=0)
    centers = centers / (np.quantile(np.linalg.norm(centers, axis=1), 0.9) or 1.0) * np.sqrt(size.sum())

    def separate(c, rounds):
        for _ in range(rounds):  # push overlapping discs apart
            d = c[:, None, :] - c[None, :, :]
            dist = np.linalg.norm(d, axis=2) + np.eye(len(names))
            overlap = np.clip(radius[:, None] + radius[None, :] + 0.5 - dist, 0, None)
            np.fill_diagonal(overlap, 0)
            if overlap.max() < 1e-3:
                break
            c = c + (d / dist[:, :, None] * overlap[:, :, None] / 2).sum(axis=1)
        return c

    centers = separate(centers, 200)
    for _ in range(150):  # compaction: pull toward the centre, keep discs apart -> tight, order kept
        centers = separate(centers * 0.97, 5)
    pos = []
    for gi, g in enumerate(names):
        members = groups.index[groups.to_numpy() == g]
        xy = layout(members, e[within & (gs == g)], seed=seed)
        arr = xy.to_numpy() - xy.to_numpy().mean(axis=0)
        span = np.linalg.norm(arr, axis=1).max() or 1.0
        pos.append(pd.DataFrame(arr / span * (radius[gi] - 0.5) + centers[gi], index=xy.index, columns=["x", "y"]))
    return pd.concat(pos)


def _spread(xy: np.ndarray, min_dist: float = 0.9, iterations: int = 150, seed: int = 0) -> np.ndarray:
    """Push apart nodes closer than ``min_dist``. Features with identical neighbours (e.g. many
    genes linked to the same few metabolites) get identical force-directed positions; this turns
    such stacks into visible clouds without changing the overall picture."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    xy = xy + rng.normal(scale=1e-3, size=xy.shape)
    for _ in range(iterations):
        pairs = cKDTree(xy).query_pairs(min_dist, output_type="ndarray")
        if len(pairs) == 0:
            break
        d = xy[pairs[:, 0]] - xy[pairs[:, 1]]
        dist = np.linalg.norm(d, axis=1, keepdims=True)
        push = d / np.maximum(dist, 1e-9) * (min_dist - dist) / 2
        delta = np.zeros_like(xy)
        np.add.at(delta, pairs[:, 0], push)
        np.add.at(delta, pairs[:, 1], -push)
        xy = xy + np.clip(delta, -min_dist, min_dist)
    return xy


MAX_DRAWN_EDGES = 20_000   # a plotted network beyond this is too heavy for the browser (~1.6 MB of figure)


def strongest_edges(edges: pd.DataFrame, max_edges: int = MAX_DRAWN_EDGES) -> pd.DataFrame:
    """At most ``max_edges`` of ``edges`` (``source, target, weight``), for drawing a network: every
    node's strongest edge (largest |weight|) first, then every node's second strongest, and so on, the
    last round filled by |weight|. Every node with an edge keeps at least its strongest one, unlike a
    global top-N, which would spend the budget on the densest cluster. All edges when there are fewer."""
    if edges is None or len(edges) <= max_edges:
        return edges
    w = edges["weight"].abs().to_numpy() if "weight" in edges else np.ones(len(edges))
    idx = np.arange(len(edges))
    ends = pd.DataFrame({"edge": np.concatenate([idx, idx]), "w": np.concatenate([w, w]),
                         "node": np.concatenate([edges["source"].to_numpy(), edges["target"].to_numpy()])})
    ends["rank"] = ends.groupby("node")["w"].rank(method="first", ascending=False)
    best = ends.groupby("edge")["rank"].min().to_numpy()       # the edge's rank at whichever end ranks it higher
    keep = np.lexsort((-w, best))[:max_edges]
    return edges.iloc[np.sort(keep)].reset_index(drop=True)


def adjacency(edges: pd.DataFrame) -> pd.DataFrame:
    """Both directions of every edge: ``feature_id, neighbor, weight``."""
    if edges is None or edges.empty:
        return pd.DataFrame(columns=["feature_id", "neighbor", "weight"])
    fwd = edges.rename(columns={"source": "feature_id", "target": "neighbor"})
    rev = edges.rename(columns={"target": "feature_id", "source": "neighbor"})
    return pd.concat([fwd, rev], ignore_index=True)[["feature_id", "neighbor", "weight"]]
