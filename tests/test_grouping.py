"""Feature-grouping methods (tools/helpers.py): correctness and reproducibility on small synthetic data."""
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from tools import helpers as hlp

NO_OUTPUT = {"output_dir": None, "output_filenames": {"node_table": "nodes", "edge_table": "edges"}}


# --- WGCNA -----------------------------------------------------------------------

def test_wgcna_correlation_equals_pearson():
    X = np.random.default_rng(0).normal(size=(25, 9))
    np.testing.assert_allclose(hlp._row_pearson_correlation(X), np.corrcoef(X), atol=1e-12)


def test_wgcna_correlation_constant_row_is_uncorrelated():
    X = np.random.default_rng(1).normal(size=(4, 6))
    X[2] = 3.0
    cor = hlp._row_pearson_correlation(X)
    assert np.all(cor[2, [0, 1, 3]] == 0.0) and cor[2, 2] == 1.0


# --- leiden_knn graph ------------------------------------------------------------

def _exact_cosine_knn(X, k):
    """Exact k-NN in the NNDescent.neighbor_graph layout: (n, k+1), self in column 0."""
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    dist = 1.0 - Xn @ Xn.T
    np.fill_diagonal(dist, -np.inf)
    idx = np.argsort(dist, axis=1)[:, : k + 1]
    d = np.take_along_axis(dist, idx, axis=1)
    d[:, 0] = 0.0
    return idx, d


def _edge_dict(edges, weights, relabel=None):
    relabel = np.arange(edges.max() + 1) if relabel is None else relabel
    return {frozenset((int(relabel[a]), int(relabel[b]))): w for (a, b), w in zip(edges, weights)}


@pytest.fixture(scope="module")
def knn_data():
    return np.random.default_rng(3).normal(size=(40, 6)), 4


def test_knn_graph_is_symmetric_union(knn_data):
    X, k = knn_data
    idx, dist = _exact_cosine_knn(X, k)
    edges, weights = hlp._symmetric_knn_edges(idx, dist, k)

    assert np.all(edges[:, 0] < edges[:, 1])
    assert len({tuple(e) for e in edges}) == len(edges)          # no duplicate pairs
    relations = {frozenset((i, int(j))) for i in range(len(X)) for j in idx[i, 1:]}
    assert set(_edge_dict(edges, weights)) == relations           # i-j iff j in kNN(i) or i in kNN(j)
    # The data must contain one-directional relations with j < i (dropped by the old j > i filter)
    assert any(j < i and i not in idx[j, 1:] for i in range(len(X)) for j in idx[i, 1:])

    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    for (a, b), w in zip(edges, weights):
        assert w == pytest.approx(max(0.0, Xn[a] @ Xn[b]))


def test_knn_graph_independent_of_row_order(knn_data):
    X, k = knn_data
    edges, weights = hlp._symmetric_knn_edges(*_exact_cosine_knn(X, k), k)
    perm = np.random.default_rng(4).permutation(len(X))
    edges_p, weights_p = hlp._symmetric_knn_edges(*_exact_cosine_knn(X[perm], k), k)

    original = _edge_dict(edges, weights)
    permuted = _edge_dict(edges_p, weights_p, relabel=perm)      # row p of X[perm] is row perm[p] of X
    assert set(permuted) == set(original)
    assert all(permuted[e] == pytest.approx(original[e]) for e in original)


def test_knn_graph_uses_first_k_real_neighbours():
    """Self may be missing or not first (duplicate rows); pynndescent pads with -1."""
    idx = np.array([[1, 2, 3], [1, 0, 2], [0, 2, 1], [3, 2, -1]])
    dist = np.full(idx.shape, 0.2)
    edges, _ = hlp._symmetric_knn_edges(idx, dist, k=2)
    assert {tuple(e) for e in edges} == {(0, 1), (0, 2), (1, 2), (2, 3)}


# --- network_modules: Louvain / Leiden -------------------------------------------

@pytest.fixture(scope="module")
def weighted_graph():
    G = nx.planted_partition_graph(6, 12, 0.5, 0.08, seed=5)
    rng = np.random.default_rng(5)
    for u, v in G.edges():
        G[u][v]["weight"] = float(rng.uniform(0.3, 1.0))
    return nx.relabel_nodes(G, {n: f"f{n}" for n in G.nodes()})


def _modules(result):
    return [sorted(g.nodes()) for _, g in result]


@pytest.mark.parametrize("method", ["louvain", "leiden"])
def test_community_detection_reproducible_with_seed(weighted_graph, method):
    first = _modules(hlp._detect_submodules(weighted_graph, method, resolution=1.0, seed=0))
    second = _modules(hlp._detect_submodules(weighted_graph, method, resolution=1.0, seed=0))
    assert first == second
    assert len(first) > 1


@pytest.mark.parametrize("method", ["louvain", "leiden"])
def test_community_detection_uses_absolute_weights(method):
    """keep_negative: true gives negative edge weights; both methods group by |r|."""
    G = nx.Graph()
    for c in "ab":
        nodes = [f"{c}{i}" for i in range(6)]
        G.add_edges_from(((u, v) for i, u in enumerate(nodes) for v in nodes[i + 1:]), weight=-0.9)
    G.add_edge("a0", "b0", weight=0.1)
    modules = sorted(_modules(hlp._detect_submodules(G, method, seed=0)))
    assert modules == [[f"a{i}" for i in range(6)], [f"b{i}" for i in range(6)]]


def test_dispatcher_passes_network_module_params(monkeypatch):
    captured = {}

    def fake_network(**kwargs):
        captured.update(kwargs)
        return pd.DataFrame({"submodule": ["submodule_1"]}, index=["f0"]), pd.DataFrame()

    monkeypatch.setattr(hlp, "plot_correlation_network", fake_network)
    hlp.group_features(data=pd.DataFrame(), method="network_modules",
                       method_params={"resolution": 2.5, "max_module_size": 50, "seed": 7},
                       datasets=[], annotation_df=None, integrated_data=None, integrated_metadata=None,
                       feature_correlation_table=pd.DataFrame(), **NO_OUTPUT)
    assert (captured["module_resolution"], captured["max_module_size"], captured["seed"]) == (2.5, 50, 7)


# --- NMF -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def planted_patterns():
    """Two non-negative block patterns; each feature has its own offset and scale (z-score-like, can be negative)."""
    rng = np.random.default_rng(6)
    n_per, n_cols = 20, 12
    patterns = [np.r_[np.ones(6), np.zeros(6)], np.r_[np.zeros(6), np.ones(6)]]
    rows, truth = [], []
    for label, pattern in enumerate(patterns):
        for _ in range(n_per):
            rows.append(rng.normal(0, 3) + rng.uniform(0.5, 5) * pattern + rng.normal(0, 0.1, n_cols))
            truth.append(label)
    df = pd.DataFrame(rows, index=[f"f{i}" for i in range(len(rows))], columns=[f"c{j}" for j in range(n_cols)])
    return df, truth


def test_minmax_scale_rows():
    X = np.array([[1.0, 3.0, 2.0], [-4.0, -4.0, -4.0], [0.0, -2.0, 2.0]])
    np.testing.assert_allclose(hlp._minmax_scale_rows(X), [[0, 1, 0.5], [0, 0, 0], [0.5, 0, 1]])


def test_nmf_assignment_removes_scale_ambiguity():
    W = np.array([[1.0, 2.0]])
    H = np.array([[10.0, 0.0], [0.0, 0.1]])                       # component 0 carries far more signal
    assert hlp._nmf_assign_components(W, H)[0] == 0
    assert np.argmax(W, axis=1)[0] == 1                           # raw W loadings would pick component 1


def test_nmf_recovers_planted_patterns(planted_patterns):
    df, truth = planted_patterns
    nodes, _ = hlp.group_features_nmf(df, k_min=2, k_max=2, seed=0, **NO_OUTPUT)
    assert adjusted_rand_score(truth, nodes.loc[df.index, "group"]) == 1.0


def test_nmf_reproducible_with_seed(planted_patterns):
    df, _ = planted_patterns
    noisy = df + np.random.default_rng(7).normal(0, 1.0, df.shape)
    first, _ = hlp.group_features_nmf(noisy, k_min=2, k_max=4, n_runs=2, seed=3, **NO_OUTPUT)
    second, _ = hlp.group_features_nmf(noisy, k_min=2, k_max=4, n_runs=2, seed=3, **NO_OUTPUT)
    pd.testing.assert_series_equal(first["group"], second["group"])


@pytest.mark.parametrize("k_min", [1, 12, 13])
def test_nmf_rejects_invalid_k_min(planted_patterns, k_min):
    df, _ = planted_patterns                                      # 12 columns
    with pytest.raises(ValueError, match="k_min"):
        hlp.group_features_nmf(df, k_min=k_min, k_max=30, **NO_OUTPUT)


# --- hierarchical clustering -----------------------------------------------------

@pytest.mark.parametrize("linkage_method", ["ward", "centroid", "median"])
def test_hierarchical_rejects_euclidean_only_linkage_with_correlation(planted_patterns, linkage_method):
    df, _ = planted_patterns
    with pytest.raises(ValueError, match="Euclidean"):
        hlp.group_features_hierarchical(df, distance_metric="correlation", linkage_method=linkage_method,
                                        **NO_OUTPUT)


def test_hierarchical_ward_with_euclidean_runs(planted_patterns):
    df, truth = planted_patterns
    scaled = pd.DataFrame(hlp._minmax_scale_rows(df.values), index=df.index)
    nodes, _ = hlp.group_features_hierarchical(scaled, distance_metric="euclidean", linkage_method="ward",
                                               height_cutoff=5.0, **NO_OUTPUT)
    assert adjusted_rand_score(truth, nodes.loc[df.index, "group"]) == 1.0


# --- what leiden_knn and wgcna save for the explorer ----------------------------------------------

def test_leiden_knn_saves_the_graph_it_grouped_on(planted_patterns, tmp_path):
    df, _ = planted_patterns
    files = {"node_table": "nodes.csv", "edge_table": "edges.csv"}
    nodes, edges = hlp.group_features_leiden_knn(df, n_neighbors=5, output_dir=str(tmp_path), output_filenames=files)
    saved = pd.read_csv(tmp_path / "edges.csv", index_col="edge_index")
    pd.testing.assert_frame_equal(saved.reset_index(drop=True), edges.reset_index(drop=True))
    assert set(edges["source"]) | set(edges["target"]) <= set(nodes.index)
    degree = pd.concat([edges["source"], edges["target"]]).value_counts()
    assert (degree.reindex(nodes.index) >= 5).all()               # union of each feature's 5 nearest neighbours
    assert edges["weight"].between(0, 1).all()                    # cosine similarity, clipped at 0
    same = nodes.loc[edges["source"], "group"].to_numpy() == nodes.loc[edges["target"], "group"].to_numpy()
    assert edges["weight"][same].sum() > 3 * edges["weight"][~same].sum()   # the communities live on this graph


def test_wgcna_saves_the_tree_its_modules_were_cut_from(planted_patterns, tmp_path):
    from scipy.cluster.hierarchy import fcluster
    from tools.explorer_bundle import structure
    df, _ = planted_patterns
    files = {"node_table": "nodes.csv", "edge_table": "edges.csv"}
    nodes, _ = hlp.group_features_wgcna(df, power=6, min_module_size=5, output_dir=str(tmp_path),
                                        output_filenames=files)
    sdir = str(tmp_path / "grouping_structure")
    Z, leaf_ids, meta = structure._saved_linkage(sdir, "wgcna_linkage")
    assert list(leaf_ids) == list(nodes.index) and meta["height_cutoff"] is not None
    # modules are whole branches of the cut (grey or merged afterwards), never part of one
    cut = fcluster(Z, t=meta["height_cutoff"], criterion="distance")
    assert (pd.crosstab(cut, nodes.loc[leaf_ids, "group"].to_numpy()).gt(0).sum(axis=1) == 1).all()
    tree = structure.wgcna_dendrogram(sdir, nodes["group"])
    modules = nodes.loc[nodes["group"] != "grey", "group"]
    assert sum(tree["leaf_sizes"]) == len(modules) and set(tree["leaf_groups"]) == set(modules)


# --- network_modules: node annotations and drawn edges -----------------------------------------

def _annotations_by_loop(G, annotation_df):
    """The former per-feature loop of _assign_node_attributes, as the reference."""
    out = {}
    cols = [c for c in annotation_df.columns if c != "feature_id"]
    for fid, rows in annotation_df.groupby("feature_id"):
        if fid in G.nodes():
            for c in cols:
                v = rows[c].dropna()
                v = v[v != "Unassigned"].unique().tolist()
                out[(fid, c)] = ";;".join(str(x) for x in v) if v else "Unassigned"
    return {(n, c): out.get((n, c), "Unassigned") for n in G.nodes() for c in cols}


@pytest.mark.parametrize("as_index", [False, True])
def test_node_annotations_match_the_per_feature_loop(as_index):
    rng = np.random.default_rng(0)
    feats = [f"tx_{i}" for i in range(30)] + [f"mx_{i}" for i in range(30)]
    rows = rng.choice(feats, 150)                                   # several rows per feature, some none
    pick = lambda vals: rng.choice(np.array(vals, dtype=object), 150)
    ann = pd.DataFrame({"feature_id": rows, "ko": pick(["K1", "K2", "Unassigned", None]),
                        "go": pick(["GO:1", "GO:2", "GO:3", "Unassigned"]), "score": pick([1.5, 2.0, None])})
    G = nx.Graph()
    G.add_nodes_from(feats[:50] + ["tx_unannotated"])
    expected = _annotations_by_loop(G, ann)
    hlp._assign_node_attributes(G, ["tx_", "mx_"], {"tx_": "red", "mx_": "blue"}, {"tx_": "a", "mx_": "b"},
                                annotation_df=ann.set_index("feature_id") if as_index else ann)
    got = {(n, c): G.nodes[n][c] for n in G.nodes() for c in ("ko", "go", "score")}
    assert got == expected
    assert G.nodes["tx_unannotated"]["go"] == "Unassigned" and G.nodes["tx_0"]["datatype_color"] == "red"


def test_strongest_edges_keeps_every_nodes_best_edges_first():
    from tools.explorer_bundle.network import strongest_edges
    # a dense clique of strong edges and a sparse chain of weak ones
    clique = [(f"a{i}", f"a{j}", 0.99) for i in range(30) for j in range(i + 1, 30)]
    chain = [(f"b{i}", f"b{i + 1}", 0.6) for i in range(20)]
    edges = pd.DataFrame(clique + chain, columns=["source", "target", "weight"])
    drawn = strongest_edges(edges, 60)
    assert len(drawn) == 60 and set(drawn.columns) == {"source", "target", "weight"}
    nodes = set(edges["source"]) | set(edges["target"])
    assert nodes <= set(drawn["source"]) | set(drawn["target"])   # a global top-60 would draw only the clique
    assert strongest_edges(edges, 10_000).equals(edges)              # under the cap: every edge
    # the rounds: with a budget of one edge per node, each node keeps its strongest edge
    star = pd.DataFrame({"source": ["c"] * 5, "target": [f"l{i}" for i in range(5)],
                         "weight": [0.9, 0.8, -0.95, 0.7, 0.85]})
    assert strongest_edges(star, 1)["target"].tolist() == ["l2"]   # |weight|: anti-correlation counts


def test_network_plot_draws_a_subset_but_tables_use_every_edge():
    G = nx.complete_graph([f"tx_{i}" for i in range(250)])
    nx.set_edge_attributes(G, 0.9, "weight")
    H = hlp._display_graph(G)
    from tools.explorer_bundle.network import MAX_DRAWN_EDGES
    assert G.number_of_edges() > MAX_DRAWN_EDGES and H.number_of_edges() == MAX_DRAWN_EDGES
    assert set(H.nodes()) == set(G.nodes())
    small = nx.path_graph(5)
    nx.set_edge_attributes(small, 0.8, "weight")
    assert hlp._display_graph(small) is small
