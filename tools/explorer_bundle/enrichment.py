"""Knowledge-driven terms concentrated in data-driven groups: stratified enrichment.

``enrichment_table`` - one-sided exact test of every annotation term in every data-driven
group. Within each data type ``s`` the number of term members falling in the group is
hypergeometric, ``X_s ~ Hypergeom(N_s, K_s, n_s)``; the p-value is ``P(sum_s X_s >= k)``,
computed by convolving the per-type distributions. Stratifying matters because groups are
often dominated by one omic (transcripts cluster with transcripts) and so are terms (a GO term
holds only genes), so an unstratified null would call composition "enrichment". For single-omic
types this is the ordinary hypergeometric test. Background: grouped features annotated with that
type (noise/grey features stay in the background, their pseudo-group is not tested). BH within
each annotation type, over every term x group pair that could share a feature (``possible_pairs``),
not only the pairs that do.

Counting units: the caller passes one representative feature per compound (the same
metabolite measured in several chromatography/polarity modes counts once).
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from tools.explorer_bundle.stats import bh_adjust
from tools.metadata import is_noise_label

# KEGG global/overview maps (map011xx/map012xx, e.g. map01100 "Metabolic pathways")
KEGG_GLOBAL_MAP_RE = re.compile(r"^(?:path:)?map01[12]\d\d$")


def dtype_of(ids) -> np.ndarray:
    return pd.Index(ids).astype(str).str.split("_").str[0].to_numpy()


# ---- stratified hypergeometric --------------------------------------------------------

def stratified_hypergeom_sf(k: int, strata: Sequence[Tuple[int, int, int]]) -> float:
    """``P(sum_s X_s >= k)`` with independent ``X_s ~ Hypergeom(N_s, K_s, n_s)``."""
    strata = [(int(N), int(K), int(n)) for N, K, n in strata if N > 0 and n > 0 and K > 0]
    if k <= 0:
        return 1.0
    if not strata:
        return 0.0 if k > 0 else 1.0
    if len(strata) == 1:
        N, K, n = strata[0]
        return float(hypergeom.sf(k - 1, N, K, n))
    pmf = np.array([1.0])
    for N, K, n in strata:
        hi = min(K, n)
        lo = max(0, n - (N - K))
        x = np.arange(lo, hi + 1)
        full = np.zeros(hi + 1)
        full[lo:] = hypergeom.pmf(x, N, K, n)
        pmf = np.convolve(pmf, full)
    return float(min(1.0, pmf[k:].sum())) if k < len(pmf) else 0.0


def stratified_p(table: pd.DataFrame, strata: Sequence[str]) -> pd.Series:
    """Vectorised over rows with columns ``k`` and ``N_<s>, K_<s>, n_<s>`` for each stratum;
    identical parameter rows are computed once."""
    cols = ["k"] + [f"{a}_{s}" for s in strata for a in ("N", "K", "n")]
    params = table[cols].astype(int)
    uniq = params.drop_duplicates()
    pv = [stratified_hypergeom_sf(r[0], [(r[1 + 3 * i], r[2 + 3 * i], r[3 + 3 * i]) for i in range(len(strata))])
          for r in uniq.itertuples(index=False)]
    lookup = pd.Series(pv, index=pd.MultiIndex.from_frame(uniq))
    return pd.Series(lookup.reindex(pd.MultiIndex.from_frame(params)).to_numpy(), index=table.index)


# ---- enrichment -------------------------------------------------------------------------

def term_feature_pairs(long_ann: pd.DataFrame, ann_type: str, groups: pd.Series, min_term_size: int,
                       exclude_global_maps: bool, max_term_fraction: Optional[float] = None) -> pd.DataFrame:
    """``feature_id, term_id, group, dtype`` of one annotation type over the features of ``groups``:
    KEGG global maps excluded (``exclude_global_maps``), terms with fewer than ``min_term_size`` such
    features or more than ``max_term_fraction`` of them dropped."""
    sub = long_ann.loc[long_ann["ann_type"] == ann_type, ["feature_id", "term_id"]]
    sub = sub[sub["feature_id"].isin(groups.index)].drop_duplicates()
    if exclude_global_maps:
        sub = sub[~sub["term_id"].astype(str).str.match(KEGG_GLOBAL_MAP_RE)]
    size = sub.groupby("term_id")["feature_id"].nunique()
    keep = size >= min_term_size
    if max_term_fraction is not None and len(sub):
        keep &= size <= max_term_fraction * sub["feature_id"].nunique()
    sub = sub[sub["term_id"].isin(size[keep].index)]
    return sub.assign(group=groups.reindex(sub["feature_id"]).to_numpy(), dtype=dtype_of(sub["feature_id"]))


def enrichment_settings(pathway_enrichment: Optional[dict]) -> dict:
    """Term/group filters from ``analysis.pathway_enrichment``, used for every term the explorer bundle
    tests (enrichment, set tests)."""
    pe = pathway_enrichment or {}
    frac = pe.get("max_term_fraction", 0.25)
    return {"min_term_size": int(pe.get("min_features_per_pathway", 2)),
            "min_group_size": int(pe.get("min_features_per_group", 2)),
            "exclude_global_maps": bool(pe.get("exclude_global_maps", True)),
            "max_term_fraction": None if frac is None else float(frac)}


ENRICH_COLUMNS = ["ann_type", "term_id", "group", "k", "K", "n", "N", "expected", "fold", "p", "padj"]


def possible_pairs(K_ts: pd.DataFrame, n_gs: pd.DataFrame) -> int:
    """Number of term x group pairs that could share a feature: in some data type the term has
    members (``K_s > 0``) and the group has annotated features (``n_s > 0``). Depends on the sizes
    only, never on the overlaps, so it is a valid multiple-testing family."""
    if K_ts.empty or n_gs.empty:
        return 0
    k_pos = (K_ts.to_numpy() > 0).astype(np.int64)
    n_pos = (n_gs.to_numpy() > 0).astype(np.int64)
    return int(((k_pos @ n_pos.T) > 0).sum())


def enrichment_table(long_ann: pd.DataFrame, groups: pd.Series, ann_types: List[str], min_term_size: int = 2,
                     min_group_size: int = 2, exclude_global_maps: bool = True,
                     max_term_fraction: Optional[float] = 0.25) -> Tuple[pd.DataFrame, dict]:
    """Long table ``ann_type, term_id, group, k, K, n, N, expected, fold, p, padj`` (pairs that share at
    least one feature), and ``{ann_type: number of pairs in the BH family}``.

    The BH family of an annotation type is every term x tested-group pair that *could* share a feature
    (``possible_pairs``); pairs that share none have p = 1. Correcting over the listed pairs only
    would choose the family by the outcome: a pair is listed because it overlaps, so a single shared
    feature between a small term and a small group would look significant."""
    group_size = groups.value_counts()
    testable_groups = set(g for g, s in group_size.items() if s >= min_group_size and not is_noise_label(g))
    frames = []
    family: dict = {}
    for at in ann_types:
        pairs = term_feature_pairs(long_ann, at, groups, min_term_size, exclude_global_maps, max_term_fraction)
        if pairs.empty:
            continue
        uni = pairs.drop_duplicates("feature_id")[["feature_id", "group", "dtype"]]
        strata = sorted(uni["dtype"].unique())
        N_s = uni.groupby("dtype").size()
        n_gs = uni.groupby(["group", "dtype"]).size().unstack(fill_value=0).reindex(columns=strata, fill_value=0)
        K_ts = pairs.groupby(["term_id", "dtype"])["feature_id"].nunique().unstack(fill_value=0) \
            .reindex(columns=strata, fill_value=0)
        tested = pairs[pairs["group"].isin(testable_groups)]
        if tested.empty:
            continue
        k = tested.groupby(["term_id", "group"])["feature_id"].nunique().rename("k").reset_index()
        expected = np.zeros(len(k))
        for s in strata:
            k[f"N_{s}"] = int(N_s.get(s, 0))
            k[f"K_{s}"] = k["term_id"].map(K_ts[s]).fillna(0).astype(int).to_numpy()
            k[f"n_{s}"] = k["group"].map(n_gs[s]).fillna(0).astype(int).to_numpy()
            expected += k[f"K_{s}"] * k[f"n_{s}"] / max(int(N_s.get(s, 0)), 1)
        k["K"] = sum(k[f"K_{s}"] for s in strata)
        k["n"] = sum(k[f"n_{s}"] for s in strata)
        k["N"] = len(uni)
        k["expected"] = expected
        k["fold"] = k["k"] / k["expected"].where(k["expected"] > 0)
        k["p"] = stratified_p(k, strata).to_numpy()
        m = possible_pairs(K_ts, n_gs.loc[n_gs.index.isin(testable_groups)])
        p = k["p"].to_numpy()
        k["padj"] = bh_adjust(np.concatenate([p, np.ones(max(m - len(p), 0))]))[:len(p)]
        family[at] = max(m, len(p))
        k.insert(0, "ann_type", at)
        frames.append(k[ENRICH_COLUMNS])
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=ENRICH_COLUMNS)
    return table, family
