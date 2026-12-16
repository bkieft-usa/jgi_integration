"""The two tests on Knowledge Groups (terms), worded the same on every page, and the selections the pages share.

The coherence test (do a Knowledge Group's features move together?) is shown on the Knowledge Groups tab, the
enrichment test (are its grouped features concentrated in one Data Group?) on the Data Groups tab. Both are called
at the sidebar FDR."""
from __future__ import annotations

import pandas as pd

from tools.explorer_bundle import covariation as cov

COHERENCE_TEST = ("The coherence test asks whether all of a Knowledge Group's features rise and fall together across "
                  "samples: it uses their abundance profiles, grouped or not, and does not depend on the Data Groups.")
ENRICHMENT_TEST = ("The enrichment test asks whether the Knowledge Group's grouped features are concentrated in one "
                   "Data Group: it uses only which Data Group each grouped feature joined, so it depends on the "
                   "grouping.")
EITHER = "A Knowledge Group can pass either test, both, or neither."

MIN_BAND_SETS = 5   # a size band with fewer distinct feature sets gets no share (one set moves it >= 20 points)


def scored_terms(b, fdr: float, ann_type=None, spanning: bool = False) -> pd.DataFrame:
    """Terms with a coherence test (optionally of one annotation type, or spanning data types only), with
    ``covaries``: coherence padj < ``fdr``."""
    t = b.terms
    if "coherence" not in t:
        return t.iloc[0:0]
    t = t[t["coherence"].notna()]
    if ann_type:
        t = t[t["ann_type"] == ann_type]
    if spanning:
        t = t[t["n_dtypes"] > 1]
    return t.assign(covaries=(t["coherence_padj"] < fdr).to_numpy())


def distinct_sets(t: pd.DataFrame) -> pd.DataFrame:
    """One row per distinct feature set: terms scored on identical features (same ``member_set``) count
    once, as the first of them by entity_id."""
    t = t.sort_index()
    return t[~t["member_set"].duplicated()]


def enriched_terms(b, fdr: float) -> pd.DataFrame:
    """Knowledge Groups whose grouped features are concentrated in one Data Group (enrichment padj < ``fdr``),
    one row per distinct grouped feature set (``enrichment_set``; identical ones are one test), the smallest
    enrichment p first, then the largest share in that Data Group (``enrichment_share``)."""
    t = b.terms
    if "enrichment_padj" not in t:
        return t.iloc[0:0]
    t = t[t["enrichment_padj"] < fdr].sort_index()
    t = t[~t["enrichment_set"].duplicated()]
    t = t.assign(enrichment_share=t["enrichment_k"] / t["enrichment_n"])
    return t.sort_values(["enrichment_p", "enrichment_share"], ascending=[True, False], kind="mergesort")


def enriched_in(t: pd.DataFrame, fdr: float) -> pd.Series:
    """The Data Group each Knowledge Group of ``t`` is enriched in (enrichment padj < ``fdr``), blank otherwise."""
    if "enrichment_padj" not in t:
        return pd.Series("", index=t.index)
    return t["enrichment_group"].where(t["enrichment_padj"] < fdr, "").fillna("")


def type_summary(b, fdr: float, spanning: bool = False) -> pd.DataFrame:
    """Per annotation type: terms scored, distinct feature sets among them, the sets that co-vary more than
    random features (padj < ``fdr``), and their share."""
    t = scored_terms(b, fdr, spanning=spanning)
    rows = []
    for a in b.ann_types:
        g = t[t["ann_type"] == a["key"]]
        if len(g):
            d = distinct_sets(g)
            rows.append({"ann_type": a["key"], "annotation": a["label"], "n_terms": len(g), "n_sets": len(d),
                         "n_covary": int(d["covaries"].sum()), "share": float(d["covaries"].mean())})
    return pd.DataFrame(rows, columns=["ann_type", "annotation", "n_terms", "n_sets", "n_covary", "share"])


def band_summary(b, fdr: float, spanning: bool = False) -> pd.DataFrame:
    """``type_summary`` per term-size band (``covariation.SIZE_BANDS``, by features scored); ``share`` is blank
    for a band with fewer than ``MIN_BAND_SETS`` distinct feature sets."""
    t = scored_terms(b, fdr, spanning=spanning)
    t = t.assign(band=t["n_scored"].map(cov.size_band))
    rows = []
    for a in b.ann_types:
        g = t[t["ann_type"] == a["key"]]
        if g.empty:
            continue
        d = distinct_sets(g)
        for band, _, _ in cov.SIZE_BANDS:
            db = d[d["band"] == band]
            rows.append({"ann_type": a["key"], "annotation": a["label"], "band": band,
                         "n_terms": int((g["band"] == band).sum()), "n_sets": len(db),
                         "n_covary": int(db["covaries"].sum()),
                         "share": float(db["covaries"].mean()) if len(db) >= MIN_BAND_SETS else None})
    return pd.DataFrame(rows, columns=["ann_type", "annotation", "band", "n_terms", "n_sets", "n_covary", "share"])


def n_enriched(t: pd.DataFrame, fdr: float) -> int:
    """Distinct grouped feature sets among the Knowledge Groups of ``t`` enriched in a Data Group at ``fdr``."""
    if "enrichment_padj" not in t:
        return 0
    return int(t.loc[t["enrichment_padj"] < fdr, "enrichment_set"].nunique())

