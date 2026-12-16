"""Knowledge Groups (annotation terms) as feature sets: which terms count, and how their features divide
among the Data Groups.

* ``term_filter_settings`` - the filters of ``analysis.pathway_enrichment`` that every use of a term
  shares (set tests, coherence, the counts below): KEGG global maps excluded (``exclude_global_maps``)
  and terms holding more than ``max_term_fraction`` of the annotated features of their type dropped.
* ``usable_terms`` - the feature-term rows that pass the filters, counting units only (one feature per
  compound).
* ``term_group_counts`` - descriptive, no test: for every term and Data Group, how many of the term's
  features the Data Group holds, and the term's size.
"""
from __future__ import annotations

import re
from typing import Optional

import numpy as np
import pandas as pd

from tools.metadata import is_noise_label

# KEGG global/overview maps (map011xx/map012xx, e.g. map01100 "Metabolic pathways")
KEGG_GLOBAL_MAP_RE = re.compile(r"^(?:path:)?map01[12]\d\d$")


def dtype_of(ids) -> np.ndarray:
    return pd.Index(ids).astype(str).str.split("_").str[0].to_numpy()


def term_filter_settings(pathway_enrichment: Optional[dict]) -> dict:
    """The term filters of ``analysis.pathway_enrichment``."""
    pe = pathway_enrichment or {}
    frac = pe.get("max_term_fraction", 0.25)
    return {"exclude_global_maps": bool(pe.get("exclude_global_maps", True)),
            "max_term_fraction": None if frac is None else float(frac)}


def usable_terms(long_ann: pd.DataFrame, units: set, settings: dict) -> pd.DataFrame:
    """Feature-term rows of ``long_ann`` (``ann_type, term_id, feature_id, ...``) that every term analysis
    uses: counting units only, KEGG global maps excluded and the largest terms (above
    ``max_term_fraction`` of the annotated features of the type) dropped."""
    sub = long_ann[long_ann["feature_id"].isin(units)].drop_duplicates(["ann_type", "term_id", "feature_id"])
    if settings["exclude_global_maps"]:
        sub = sub[~sub["term_id"].astype(str).str.match(KEGG_GLOBAL_MAP_RE)]
    frac = settings.get("max_term_fraction")
    if frac is not None and len(sub):
        n_ann = sub.groupby("ann_type")["feature_id"].transform("nunique")
        size = sub.groupby(["ann_type", "term_id"])["feature_id"].transform("size")
        sub = sub[size <= frac * n_ann]
    return sub.reset_index(drop=True)


def term_pairs(usable: pd.DataFrame) -> pd.DataFrame:
    """``entity_id, feature_id`` of the rows of ``usable_terms``."""
    return pd.DataFrame({"entity_id": (usable["ann_type"] + "::" + usable["term_id"].astype(str)).to_numpy(),
                         "feature_id": usable["feature_id"].to_numpy()})


def term_group_counts(usable: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """``ann_type, term_id, group, k, k_<dtype>..., K``: for every term of ``usable`` (``usable_terms``) and
    every Data Group (``groups``: feature -> group; noise / unassigned labels are not Data Groups) holding at
    least one of its features, ``k`` the term's features in the Data Group (per data type in ``k_<dtype>``)
    and ``K`` all of the term's features in the integrated data. Counts, not a test."""
    u = usable[["ann_type", "term_id", "feature_id"]]
    K = u.groupby(["ann_type", "term_id"]).size().rename("K")
    g = groups.reindex(u["feature_id"]).to_numpy()
    real = pd.notna(g) & ~pd.Series(g).map(lambda x: is_noise_label(x) if isinstance(x, str) else True).to_numpy()
    sub = u[real].assign(group=g[real], dtype=dtype_of(u.loc[real, "feature_id"]))
    keys = ["ann_type", "term_id", "group"]
    if sub.empty:
        return pd.DataFrame(columns=keys + ["k", "K"])
    per = sub.groupby(keys + ["dtype"]).size().unstack(fill_value=0)
    out = per.add_prefix("k_").reset_index()
    out.insert(3, "k", per.sum(axis=1).to_numpy())
    out = out.merge(K.reset_index(), on=["ann_type", "term_id"], how="left")
    return out.sort_values(["ann_type", "term_id", "k"], ascending=[True, True, False]).reset_index(drop=True)
