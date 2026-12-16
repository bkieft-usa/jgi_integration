"""Synthetic run directories (CSV outputs shaped like a real pipeline run) for explorer tests.

Design: 6 organisms x 4 replicates, organisms nested in 2 lineages; 8 groups of 25 features
(tx and mx mixed) sharing a latent profile. Planted signals:
* group_1 is strongly up in organism o0 (feature- and group-level association);
* KEGG module M00001 is carried by 12 features of group_1 plus 2 elsewhere (coherent, concentrated);
* M00099 is spread at random (not coherent, spread over the groups).
MS redundancy: mx_013_hilic_pos and mx_014_hilic_pos share a compound key (the first has the
better library score); mx_008_hilic_pos is the [M+Na]+ adduct of mx_009_hilic_pos (same RT,
m/z + 21.98194, near-identical profile).
Not selected: tx_extra0..4 are integrated and tested but were not selected for grouping, so they
have z-scores and test results but no group or network position.
Raw data: raw_data.csv holds RAW_EXTRA more features per data type than the integrated data (the
features the data-processing filters removed).
Context (display only):
* molecular network: mx_003 (group_1) - mx_203 - mx_204 form one family (MF1), mx_103 - mx_104 another
  (MF2); an edge to mx_999_hilic_pos (not in the data) is dropped;
* genome (window 10): on chr1 tx_g0f0, tx_g0f1, tx_g0f2 (group_1) sit 4, 3 and 2 genes from the unannotated
  tx_extra1 (one gene between them is not in the data); tx_extra2 is 23 genes from them; on chr2 tx_extra3
  (GFF product "ABC transporter permease", no annotation) is next to tx_g1f0. Coordinates exceed 2^24.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ORGS = [f"o{i}" for i in range(6)]
REPS = 4
RAW_EXTRA = {"tx": 7, "mx": 3}   # features in raw_data.csv that the data-processing filters removed


def make_run(root: str, method: str = "hierarchical_clustering", seed: int = 0, unnamed_index: bool = True,
             latent_factors: bool = False) -> str:
    """``latent_factors``: also run the latent_factors stage (MOFA+, two restarts) on the run."""
    rng = np.random.default_rng(seed)
    samples = [f"{o}-L{1 if i < 3 else 2}-{r}" for i, o in enumerate(ORGS) for r in range(1, REPS + 1)]
    meta = pd.DataFrame({
        "tx": [f"raw_tx_{s}" for s in samples],
        "mx_hilic_pos": [f"raw_mx_{s}" for s in samples],
        "organism": [s.split("-")[0] for s in samples],
        "lineage": [s.split("-")[1] for s in samples],
        "group": [s.rsplit("-", 1)[0] for s in samples],
        "replicate": [int(s.rsplit("-", 1)[1]) for s in samples],
        "unique_group": samples,
    })
    n_groups, per = 8, 25
    feats, labels = [], []
    for g in range(n_groups):
        for k in range(per):
            # every group spans both data types except the next-to-last, which is transcripts only
            dt = "tx" if (k % 5) < 3 or g == n_groups - 2 else "mx"
            feats.append(f"{dt}_g{g}f{k}" if dt == "tx" else f"{dt}_{g}{k:02d}_hilic_pos")
            labels.append(f"group_{g + 1}")
    org_idx = np.array([ORGS.index(o) for o in meta["organism"]])
    latent = rng.normal(0, 1, (n_groups, len(ORGS)))
    log = np.empty((len(feats), len(samples)))
    for i, lab in enumerate(labels):
        g = int(lab.split("_")[1]) - 1
        prof = latent[g][org_idx] * 1.5
        if g == 0:
            prof = prof + 4.0 * (org_idx == 0)
        log[i] = 8 + prof + rng.normal(0, 0.4, len(samples))
    if method == "hdbscan":  # last group becomes noise: no shared profile
        for i, lab in enumerate(labels):
            if lab == f"group_{n_groups}":
                log[i] = 8 + rng.normal(0, 1.0, len(samples))
                labels[i] = "noise"
    log_df = pd.DataFrame(log, index=feats, columns=samples)
    log_df.loc["mx_008_hilic_pos"] = log_df.loc["mx_009_hilic_pos"] + rng.normal(0, 0.02, len(samples)) - 1.0
    z = log_df.sub(log_df.mean(axis=1), axis=0).div(log_df.std(axis=1), axis=0)

    proc = os.path.join(root, "Proj", "Dataset_Processing--aaaaaaaa")
    a = os.path.join(proc, "Analysis--bbbbbbbb")
    os.makedirs(a, exist_ok=True)
    for ds, ddir, idcol in (("tx", "transcriptomics", "OG"), ("mx", "metabolomics", "CompoundID")):
        os.makedirs(os.path.join(proc, ddir), exist_ok=True)
        sub = log_df[log_df.index.str.startswith(f"{ds}_")].copy()
        sub.index = [i[len(ds) + 1:] for i in sub.index]
        sub.index.name = idcol
        if ds == "tx":  # integrated features that feature selection left out of the grouping
            extra = pd.DataFrame(8 + rng.normal(0, 0.05, (5, len(samples))), columns=samples,
                                 index=pd.Index([f"extra{i}" for i in range(5)], name=idcol))
            sub = pd.concat([sub, extra])
            extra_log = extra.set_axis([f"tx_{i}" for i in extra.index])
        sub.to_csv(os.path.join(proc, ddir, "outlier_filtered_data.csv"))
        dropped = pd.DataFrame(0.0, columns=samples, index=pd.Index([f"filtered{i}" for i in range(RAW_EXTRA[ds])],
                                                                    name=idcol))
        pd.concat([sub, dropped]).to_csv(os.path.join(proc, ddir, "raw_data.csv"))   # features the filters removed
        sub.to_csv(os.path.join(proc, ddir, "log_data.csv"))
        detected = (sub > 6.5).astype(int) if ds == "mx" else pd.DataFrame(1, index=sub.index, columns=sub.columns)
        detected.to_csv(os.path.join(proc, ddir, "detected_mask.csv"))
        with open(os.path.join(proc, ddir, "input_report.json"), "w") as fh:
            json.dump({"data_type": ds, "input_state": "prenormalized", "detected_scale": "log"}, fh)

    # context: molecular network (mx) and genome coordinates (tx), as the annotate stage writes them
    net = pd.DataFrame([("mx_003_hilic_pos", "mx_203_hilic_pos", 0.90), ("mx_203_hilic_pos", "mx_204_hilic_pos", 0.80),
                        ("mx_204_hilic_pos", "mx_203_hilic_pos", 0.85), ("mx_103_hilic_pos", "mx_104_hilic_pos", 0.75),
                        ("mx_003_hilic_pos", "mx_999_hilic_pos", 0.95)], columns=["source", "target", "cosine"])
    net.index.name = "edge"
    net.to_csv(os.path.join(proc, "metabolomics", "molecular_network.csv"))
    chr1 = ["g0f0", "g0f1", "g0f2", "orphan_a", "extra1"] + [f"orphan_{i}" for i in range(20)] + ["extra2"]
    genes = [("chr1", g, 40_000_000 + 1000 * i, "+" if i % 3 else "-") for i, g in enumerate(chr1)]
    genes += [("chr2", "g1f0", 500, "+"), ("chr2", "extra3", 1500, "+")]
    gc = pd.DataFrame({"gene_id": [g for _, g, _, _ in genes], "seqid": [s for s, _, _, _ in genes],
                       "start": [p for _, _, p, _ in genes], "end": [p + 800 for _, _, p, _ in genes],
                       "strand": [t for _, _, _, t in genes],
                       "product": ["ABC transporter permease" if g == "extra3" else None for _, g, _, _ in genes]},
                      index=pd.Index([f"tx_{g}" for _, g, _, _ in genes], name="feature_id"))
    gc["name"] = gc["product"]
    gc.to_csv(os.path.join(proc, "transcriptomics", "gene_coordinates.csv"))

    zf = z.copy()
    zf.index.name = "features"
    z_extra = extra_log.sub(extra_log.mean(axis=1), axis=0).div(extra_log.std(axis=1), axis=0)
    pd.concat([zf, z_extra]).rename_axis("features").to_csv(os.path.join(a, "integrated_data.csv"))
    zf.to_csv(os.path.join(a, "integrated_data_selected.csv"))
    meta.to_csv(os.path.join(a, "integrated_metadata.csv"), index=unnamed_index)

    # annotations
    ann = pd.DataFrame({"feature_id": feats})
    ann["kegg_module"] = "Unassigned"
    ann["kegg_module_name"] = "Unassigned"
    g1 = [i for i, l in enumerate(labels) if l == "group_1"]
    for i in g1[:12]:
        ann.loc[i, ["kegg_module", "kegg_module_name"]] = ["M00001", "Glycolysis"]
    others = [i for i, l in enumerate(labels) if l not in ("group_1",)]
    for i in rng.choice(others, 2, replace=False):
        ann.loc[i, ["kegg_module", "kegg_module_name"]] = ["M00001", "Glycolysis"]
    for i in rng.choice(len(feats), 30, replace=False):
        cur = ann.loc[i, "kegg_module"]
        ann.loc[i, ["kegg_module", "kegg_module_name"]] = (
            ["M00099", "Random module"] if cur == "Unassigned" else [f"{cur};M00099", f"Glycolysis;Random module"])
    # background: 20 small modules on 120 random features, so the annotated universe is realistic
    for i in rng.choice(len(feats), 120, replace=False):
        cur, name = ann.loc[i, "kegg_module"], ann.loc[i, "kegg_module_name"]
        mod = f"M002{rng.integers(0, 20):02d}"
        ann.loc[i, ["kegg_module", "kegg_module_name"]] = (
            [mod, "Background module"] if cur == "Unassigned" else [f"{cur};{mod}", f"{name};Background module"])
    ann["kegg_pathway"] = np.where(np.arange(len(feats)) % 7 == 0, "path:map00010;path:map01100", "Unassigned")
    ann["kegg_pathway_name"] = np.where(ann["kegg_pathway"] != "Unassigned", "Glycolysis;Metabolic pathways",
                                        "Unassigned")
    ann["metacyc_pathway"] = np.where(np.arange(len(feats)) % 5 == 0, "GLYCOLYSIS;PWY-5484", "Unassigned")
    ann["metacyc_pathway_name"] = np.where(ann["metacyc_pathway"] != "Unassigned",
                                           "glycolysis I;glycolysis II", "Unassigned")
    is_tx = ann["feature_id"].str.startswith("tx_")
    ann["tx_COG24_CATEGORY_ACC"] = np.where(is_tx, np.where(np.arange(len(feats)) % 2 == 0, "C", "C;;E"), "Unassigned")
    ann["tx_COG24_CATEGORY"] = np.where(is_tx, np.where(np.arange(len(feats)) % 2 == 0, "Energy",
                                                        "Energy;;Amino acids"), "Unassigned")
    ann["tx_AAI_avg"] = np.where(is_tx, rng.uniform(0.5, 1, len(feats)).round(3).astype(str), "Unassigned")
    ann["mx_superclass"] = np.where(~is_tx, np.where(np.arange(len(feats)) % 3 == 0, "Lipids", "Organic acids"),
                                    "Unassigned")
    ann["mx_Compound_Name"] = np.where(~is_tx, [f"compound {i}" for i in range(len(feats))], "Unassigned")
    mx_rows = ~is_tx
    ann["mx_mz"] = np.where(mx_rows, 100 + 3.1 * np.arange(len(feats)), np.nan)
    ann["mx_rt"] = np.where(mx_rows, 1 + 0.37 * np.arange(len(feats)) % 12, np.nan)
    ann["mx_compound_key"] = ""
    ann["mx_library_score"] = np.nan
    pos = {f: i for i, f in enumerate(feats)}
    ann.loc[[pos["mx_013_hilic_pos"], pos["mx_014_hilic_pos"]], "mx_compound_key"] = "AAAAAAAAAAAAAA"
    ann.loc[[pos["mx_013_hilic_pos"], pos["mx_014_hilic_pos"]], "mx_library_score"] = [0.95, 0.80]
    i3, i4 = pos["mx_008_hilic_pos"], pos["mx_009_hilic_pos"]
    ann.loc[i3, "mx_rt"] = ann.loc[i4, "mx_rt"] + 0.02
    ann.loc[i3, "mx_mz"] = ann.loc[i4, "mx_mz"] + 21.981943
    extra_ann = pd.DataFrame({"feature_id": [f"tx_extra{i}" for i in range(5)]})
    for c in ann.columns.drop("feature_id"):
        extra_ann[c] = np.nan if c in ("mx_mz", "mx_rt", "mx_library_score") else ("" if c == "mx_compound_key"
                                                                                    else "Unassigned")
    extra_ann.loc[0, ["kegg_module", "kegg_module_name"]] = ["M00099", "Random module"]
    ann = pd.concat([ann, extra_ann], ignore_index=True)
    ann.to_csv(os.path.join(a, "feature_annotation_table.csv"), index=unnamed_index)

    nodes = pd.DataFrame({"group": labels, "datatype_color": "#000", "datatype_shape": "circle"},
                         index=pd.Index(feats, name="node_id"))
    nodes.to_csv(os.path.join(a, "feature_network_node_table.csv"))
    edges = pd.DataFrame(columns=["source", "target", "weight"])
    if method in ("network_modules", "leiden_knn"):  # both save the network their groups came from
        rows = []
        for g in sorted(set(labels)):
            mem = [f for f, l in zip(feats, labels) if l == g]
            for i in range(len(mem) - 1):
                rows.append((mem[i], mem[i + 1], 0.95))
                rows.append((mem[i + 1], mem[i], 0.95))  # duplicates in both directions, as in real runs
        edges = pd.DataFrame(rows, columns=["source", "target", "weight"])
    edges.index.name = "edge_index"
    edges.to_csv(os.path.join(a, "feature_network_edge_table.csv"))

    if method == "hierarchical_clustering":
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import pdist
        Z = linkage(pdist(z.values, metric="correlation"), method="average")
        sdir = os.path.join(a, "grouping_structure")
        os.makedirs(sdir, exist_ok=True)
        pd.DataFrame(Z, columns=["left", "right", "distance", "size"]).to_csv(
            os.path.join(sdir, "hierarchical_linkage.csv"), index=False)
        pd.Series(feats, name="feature_id").to_csv(os.path.join(sdir, "hierarchical_linkage_leaf_ids.csv"), index=False)
        # make saved groups consistent with the linkage cut so the faithful tree is exercised
        cut = fcluster(Z, t=n_groups, criterion="maxclust")
        nodes["group"] = [f"group_{c}" for c in cut]
        # keep the planted group's name: relabel the cluster holding most of group_1's features
        main = pd.Series(cut[:per]).mode().iloc[0]
        relabel = {f"group_{main}": "group_1", "group_1": f"group_{main}"}
        nodes["group"] = nodes["group"].replace(relabel)
        nodes.to_csv(os.path.join(a, "feature_network_node_table.csv"))
        with open(os.path.join(sdir, "hierarchical_linkage.json"), "w") as fh:
            json.dump({"distance_metric": "correlation", "linkage_method": "average", "height_cutoff": None}, fh)
    if method == "wgcna":
        # a WGCNA-shaped tree: cut into clusters, then one cluster left grey and two non-sibling clusters merged
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import pdist
        Z = linkage(pdist(z.values, metric="correlation"), method="average")
        cut = fcluster(Z, t=n_groups, criterion="maxclust")
        height = float((Z[-n_groups, 2] + Z[-n_groups + 1, 2]) / 2)
        first_merge = {int(a) for a in Z[-1, :2]}                 # the root's two halves
        left = [c for c in sorted(set(cut)) if np.isin(np.flatnonzero(cut == c), _leaves_under(Z, max(first_merge))).all()]
        right = [c for c in sorted(set(cut)) if c not in left]
        merged = {left[0]: "module_1", right[0]: "module_1"}       # far apart in the tree: merged afterwards
        grey = right[-1] if len(right) > 1 else left[-1]
        names = {c: merged.get(c, "grey" if c == grey else f"module_{c + 1}") for c in set(cut)}
        nodes["group"] = [names[c] for c in cut]
        nodes.to_csv(os.path.join(a, "feature_network_node_table.csv"))
        sdir = os.path.join(a, "grouping_structure")
        os.makedirs(sdir, exist_ok=True)
        os.makedirs(os.path.join(a, "wgcna_results"), exist_ok=True)
        pd.DataFrame(Z, columns=["left", "right", "distance", "size"]).to_csv(os.path.join(sdir, "wgcna_linkage.csv"),
                                                                              index=False)
        pd.Series(feats, name="feature_id").to_csv(os.path.join(sdir, "wgcna_linkage_leaf_ids.csv"), index=False)
        with open(os.path.join(sdir, "wgcna_linkage.json"), "w") as fh:
            json.dump({"distance_metric": "1 - TOM", "linkage_method": "average", "height_cutoff": height,
                       "min_module_size": 5, "merge_cut_height": 0.25}, fh)
    if latent_factors:
        from tools import latent_factors as lf
        lf.run_stage(a, {"tx": os.path.join(proc, "transcriptomics"), "mx": os.path.join(proc, "metabolomics")},
                     "paired", {"n_restarts": 2, "n_factors": 6})
    return a


def _leaves_under(Z, node: int) -> np.ndarray:
    """Original leaves under ``node`` of linkage ``Z``."""
    n = len(Z) + 1
    stack, out = [node], []
    while stack:
        x = stack.pop()
        if x < n:
            out.append(x)
        else:
            stack += [int(Z[x - n, 0]), int(Z[x - n, 1])]
    return np.array(out)


def run_info(method: str) -> dict:
    return {"project_name": "Proj", "data_processing_hash": "aaaaaaaa", "analysis_hash": "bbbbbbbb",
            "replicate_pairing": "paired", "grouping_method": method,
            "grouping_params": {"metric": "euclidean", "min_cluster_size": 5, "min_samples": 3}}
