"""Is a Knowledge Group (annotation term) concentrated in one Data Group? The enrichment test.

This asks where a term's *grouped* features went, which depends on the grouping. It is a different
question from ``covariation.term_covariation`` (the coherence test: do all of a term's features rise and
fall together across samples?), which does not use the Data Groups at all.

``term_enrichment`` - one test per term, not one per term x Data Group pair. Within each data type ``s``,
the number of the term's grouped features that fall in Data Group ``g`` would be hypergeometric,
``X_s ~ Hypergeom(N_s, K_s, n_gs)``, if Data Group membership were unrelated to the term. Each Data Group
is scored by ``P(sum_s X_s >= k_g)``, the per-type distributions convolved, so a Data Group dominated by one
data type does not look enriched for a term of that type. A Data Group holding fewer than ``MIN_K`` (2) of the
term's grouped features scores 1: one feature in a Data Group is not concentration, and a lone feature in a
small Data Group would otherwise score near zero (``P(X >= 1)`` is about ``n_g K / N``) and win the minimum,
for the term and for most random sets alike, which drowns real concentration in a large Data Group. The
term's statistic is the smallest score over the Data Groups, that of its best Data Group. The p-value compares it with random sets of grouped features
with the term's number per data type, drawn from the grouped features carrying the same annotation type
(min-p, Westfall & Young 1993). This accounts for looking at every Data Group, for their sizes and for their
dependence. ``p = (1 + r) / (1 + n)``, with the sequential Monte Carlo of ``covariation`` (Phipson & Smyth
2010; Besag & Clifford 1991).

Benjamini-Hochberg runs once across all annotation types, over distinct grouped feature sets. Terms with
identical grouped features, in any annotation type, are one test (``enrichment_set``: the first of them by
annotation type, then ID, under whose annotation type it is scored) and share its result. Correcting per
annotation type would give each of the ~20 types its own 5% allowance; with few true hits, that lets a false
call through in about half of the runs. A term is enriched in its best Data Group when its padj is below the
FDR.

Only grouped features count: noise / unassigned is not a Data Group, and features outside the Data Groups
are left out. A term whose features are grouped more often (e.g. because they vary more) therefore does not
look enriched. Terms need ``min_grouped`` grouped features.

Counting units: the caller passes one representative feature per compound.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from tools.explorer_bundle import covariation as cov
from tools.explorer_bundle.knowledge import dtype_of
from tools.explorer_bundle.stats import bh_adjust
from tools.metadata import is_noise_label

ENRICHMENT_COLUMNS = ["entity_id", "enrichment_n", "enrichment_group", "enrichment_k", "enrichment_n_random",
                      "enrichment_p", "enrichment_padj", "enrichment_set", "enrichment_n_same"]
_RESULT = ["enrichment_group", "enrichment_k", "enrichment_n_random", "enrichment_p"]
MIN_K = 2       # fewest of a term's grouped features in a Data Group that can make it concentrated there


def stratified_tails(N: Dict[str, int], n_gs: Dict[str, np.ndarray], comp: Tuple[Tuple[str, int], ...]) -> np.ndarray:
    """Data Groups x (K + 1): ``P(sum_s X_s >= k)`` for ``k = 0..K``, with independent
    ``X_s ~ Hypergeom(N[s], K_s, n_gs[s][g])`` for each ``(s, K_s)`` of ``comp``."""
    pmf = None
    for s, K in comp:
        p = hypergeom.pmf(np.arange(K + 1)[None, :], N[s], K, n_gs[s][:, None])
        pmf = p if pmf is None else np.stack([np.convolve(a, b) for a, b in zip(pmf, p)])
    return np.minimum(1.0, np.cumsum(pmf[:, ::-1], axis=1)[:, ::-1])


def concentration_scores(N: Dict[str, int], n_gs: Dict[str, np.ndarray], comp: Tuple[Tuple[str, int], ...]) -> np.ndarray:
    """``stratified_tails`` with the scores of fewer than ``MIN_K`` features set to 1: the score of a Data Group
    holding ``k`` of a term's grouped features, for ``k = 0..K``."""
    T = stratified_tails(N, n_gs, comp)
    T[:, :MIN_K] = 1.0
    return T


def _random_best(T: np.ndarray, rng, pools, comp, n_sets: int) -> np.ndarray:
    """Sorted best-Data-Group scores (``T``: ``concentration_scores``) of ``n_sets`` random sets of composition
    ``comp`` drawn from ``pools`` (Data Group codes of the grouped features, per data type)."""
    G, m = T.shape[0], sum(k for _, k in comp)
    step = max(1, cov._CHUNK_VALUES // max(m, G))
    out = []
    for start in range(0, n_sets, step):
        n = min(step, n_sets - start)
        codes = cov._draw(rng, pools, comp, n)
        counts = np.bincount((np.arange(n)[:, None] * G + codes).ravel(), minlength=n * G).reshape(n, G)
        out.append(T[np.arange(G)[None, :], counts].min(axis=1))
    return np.sort(np.concatenate(out))


def term_enrichment(usable: pd.DataFrame, groups: pd.Series, min_grouped: int = 3, n_random: int = cov.N_RANDOM,
                    max_random: int = cov.MAX_RANDOM, seed: int = 0) -> pd.DataFrame:
    """``ENRICHMENT_COLUMNS`` for every term of ``usable`` (``knowledge.usable_terms``: counting units) with at
    least ``min_grouped`` features in a Data Group (``groups``: feature -> group; noise is not a Data Group).

    ``enrichment_n``: the term's grouped features; ``enrichment_group``: its best Data Group (smallest
    ``concentration_scores`` score, then the most of its features, then the first by name; a term with no Data
    Group holding ``MIN_K`` of its features scores 1 everywhere and gets p = 1); ``enrichment_k``: its features
    there;
    ``enrichment_p``: the share of random sets whose best Data Group scores at least as well;
    ``enrichment_padj``: BH across all annotation types over distinct grouped feature sets;
    ``enrichment_set``: the term the test is counted under; ``enrichment_n_same``: terms sharing it."""
    g = groups.reindex(usable["feature_id"]).to_numpy()
    real = np.array([isinstance(x, str) and not is_noise_label(x) for x in g], dtype=bool)
    grouped = usable.loc[real, ["ann_type", "term_id", "feature_id"]].assign(
        group=g[real], dtype=dtype_of(usable.loc[real, "feature_id"]))
    rng = np.random.default_rng(seed)
    rows = []
    first_with: Dict[tuple, str] = {}       # grouped features -> the first term scored on them
    for at, sub in grouped.groupby("ann_type", sort=True):
        feats = sub.drop_duplicates("feature_id")
        codes, names = pd.factorize(feats["group"], sort=True)
        code_of = pd.Series(codes, index=feats["feature_id"].to_numpy())
        by_type = dict(tuple(feats.groupby("dtype")))
        N = {s: len(f) for s, f in by_type.items()}
        n_gs = {s: f.groupby("group").size().reindex(names, fill_value=0).to_numpy() for s, f in by_type.items()}
        pools = {s: code_of[f["feature_id"].to_numpy()].to_numpy() for s, f in by_type.items()}
        tails: Dict[tuple, np.ndarray] = {}
        nulls: Dict[tuple, np.ndarray] = {}     # composition -> sorted random best scores
        for tid, t in sub.groupby("term_id", sort=True):
            if len(t) < min_grouped:
                continue
            eid = f"{at}::{tid}"
            members = tuple(sorted(t["feature_id"]))
            if members in first_with:
                rows.append((eid, len(t), None, None, None, None, first_with[members]))
                continue
            first_with[members] = eid
            comp = tuple(sorted((s, int(k)) for s, k in t["dtype"].value_counts().items()))
            if comp not in tails:
                tails[comp] = concentration_scores(N, n_gs, comp)
            T = tails[comp]
            k = np.bincount(code_of[t["feature_id"].to_numpy()].to_numpy(), minlength=len(names))
            score = T[np.arange(len(names)), k]
            best = int(np.lexsort((-k, score))[0])      # smallest score, then most features, then name
            if comp not in nulls:
                nulls[comp] = _random_best(T, rng, pools, comp, n_random)
            null = nulls[comp]
            reach = int(np.searchsorted(null, score[best], side="right"))
            while reach < cov.MIN_EXCEED and len(null) < max_random:
                more = _random_best(T, rng, pools, comp, min(9 * len(null), max_random - len(null)))
                null = nulls[comp] = np.sort(np.concatenate([null, more]))
                reach = int(np.searchsorted(null, score[best], side="right"))
            rows.append((eid, len(t), names[best], int(k[best]), len(null), (1 + reach) / (1 + len(null)), eid))
    out = pd.DataFrame(rows, columns=["entity_id", "enrichment_n"] + _RESULT + ["enrichment_set"])
    if out.empty:
        return pd.DataFrame(columns=ENRICHMENT_COLUMNS)
    tested = out[out["entity_id"] == out["enrichment_set"]].set_index("entity_id")
    for c in _RESULT:
        out[c] = out["enrichment_set"].map(tested[c])
    out["enrichment_padj"] = out["enrichment_set"].map(
        pd.Series(bh_adjust(tested["enrichment_p"].to_numpy(dtype=float)), index=tested.index))
    out["enrichment_n_same"] = out.groupby("enrichment_set")["entity_id"].transform("size").astype(int)
    out = out.astype({"enrichment_k": int, "enrichment_n_random": int, "enrichment_p": float})
    return out[ENRICHMENT_COLUMNS]
