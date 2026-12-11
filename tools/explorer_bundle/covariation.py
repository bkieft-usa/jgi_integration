"""Do knowledge-driven terms agree with the data? Descriptive only: nothing here is a test.

``term_covariation`` - per term, its coherence: the mean Pearson correlation between the z-profiles
of its members (the same measure as a data-driven group's coherence), set beside the coherence of
random sets of features: the same number of features of each data type, drawn from the features
annotated with the same annotation type. Drawing from the term's own annotation type keeps what all
such features share (e.g. metabolic genes that respond together) out of the comparison, so a term
stands out only when its members co-vary more than features of its kind in general. A term
"co-varies more than random features" when its coherence is above at least ``COVARY_PERCENTILE`` %
of the random sets. About 5 % of terms pass by chance, so the share of terms that pass, per annotation
type, is the readout; one borderline term is not a finding. The correlation is signed: members that
move in opposite directions cancel, so a term split into two opposite camps scores low even though
it responds (its set test and profile show that). Small terms have a wide random range.

``term_spread`` - how a term's grouped features divide among data-driven groups: groups spanned, the
largest share in one group (and that group), and the median number of groups that random sets of
grouped features (same number per data type, from the grouped features carrying a term of the same
annotation type) span. Fewer groups than random features means the grouping pulled the term's
members together, even when no single group holds most of them.

Counting units: the caller passes one representative feature per compound.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from tools.metadata import is_noise_label

N_RANDOM = 1000           # random sets per (annotation type, composition)
COVARY_PERCENTILE = 95    # a term co-varies more than random when above this share of random sets
_CHUNK_VALUES = 4_000_000  # random sets are evaluated in chunks of at most this many matrix values

COVARIATION_COLUMNS = ["entity_id", "n_scored", "coherence", "coherence_random", "coherence_random_95",
                       "random_percentile", "covaries"]
SPREAD_COLUMNS = ["ann_type", "term_id", "concentration", "top_group", "n_groups", "n_groups_random"]


def dtype_of(ids) -> np.ndarray:
    return pd.Index(ids).astype(str).str.split("_").str[0].to_numpy()


def unit_rows(Z: np.ndarray) -> np.ndarray:
    """Rows centred and scaled to unit length (zero rows stay zero)."""
    Z = np.nan_to_num(np.asarray(Z, dtype=float))
    Zc = Z - Z.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(Zc, axis=1, keepdims=True)
    return np.divide(Zc, norms, out=np.zeros_like(Zc), where=norms > 0)


def mean_correlation(U: np.ndarray) -> np.ndarray:
    """Mean pairwise Pearson correlation within each set of ``U`` (sets x members x samples, rows from
    ``unit_rows``): ``(|sum of rows|^2 - m) / (m (m - 1))``; nan for sets of one."""
    m = U.shape[1]
    if m < 2:
        return np.full(U.shape[0], np.nan)
    s = U.sum(axis=1)
    return ((s * s).sum(axis=1) - m) / (m * (m - 1))


def _draw(rng: np.random.Generator, pools: Dict[str, np.ndarray], comp: Tuple[Tuple[str, int], ...],
          n_sets: int) -> np.ndarray:
    """``n_sets`` x m row indices: ``k`` features drawn without replacement from ``pools[d]`` for
    each ``(d, k)`` of ``comp``."""
    parts = []
    for d, k in comp:
        pool = pools[d]
        parts.append(np.stack([rng.choice(pool, k, replace=False) for _ in range(n_sets)]))
    return np.concatenate(parts, axis=1)


def _random_coherence(U: np.ndarray, rng, pools, comp, n_sets: int) -> np.ndarray:
    m = sum(k for _, k in comp)
    chunk = max(1, _CHUNK_VALUES // max(m * U.shape[1], 1))
    out = []
    for start in range(0, n_sets, chunk):
        idx = _draw(rng, pools, comp, min(chunk, n_sets - start))
        out.append(mean_correlation(U[idx]))
    return np.sort(np.concatenate(out))


def term_covariation(z: pd.DataFrame, pairs: pd.DataFrame, min_size: int = 3, n_random: int = N_RANDOM,
                     seed: int = 0) -> pd.DataFrame:
    """``COVARIATION_COLUMNS`` for every term of ``pairs`` (``entity_id = ann_type::term_id, feature_id``,
    counting units) with at least ``min_size`` features in ``z`` (features x samples z-scores).

    Random sets come from the features of ``pairs`` with the term's annotation type, drawn per data type;
    a term whose data type has fewer annotated features than it needs is not scored."""
    sub = pairs[pairs["feature_id"].isin(z.index)].drop_duplicates()
    if sub.empty:
        return pd.DataFrame(columns=COVARIATION_COLUMNS)
    row_of = pd.Series(np.arange(len(z)), index=z.index)
    U = unit_rows(z.to_numpy(dtype=float))
    sub = sub.assign(row=row_of.reindex(sub["feature_id"]).to_numpy(), dtype=dtype_of(sub["feature_id"]),
                     ann_type=sub["entity_id"].str.split("::").str[0])
    rng = np.random.default_rng(seed)
    rows = []
    for at, at_sub in sub.groupby("ann_type", sort=True):
        feats = at_sub.drop_duplicates("row")
        pools = {d: np.sort(g["row"].to_numpy()) for d, g in feats.groupby("dtype")}
        cache: Dict[tuple, np.ndarray] = {}
        for eid, t in at_sub.groupby("entity_id", sort=True):
            if len(t) < min_size:
                continue
            counts = t["dtype"].value_counts()
            comp = tuple(sorted((d, int(k)) for d, k in counts.items()))
            if any(k > len(pools[d]) - 1 for d, k in comp):   # the term is (nearly) its whole background
                continue
            if comp not in cache:
                cache[comp] = _random_coherence(U, rng, pools, comp, n_random)
            null = cache[comp]
            obs = float(mean_correlation(U[t["row"].to_numpy()][None])[0])
            pct = 100.0 * np.searchsorted(null, obs, side="left") / len(null)
            rows.append((eid, len(t), obs, float(np.median(null)), float(np.percentile(null, COVARY_PERCENTILE)),
                         pct, bool(pct >= COVARY_PERCENTILE)))
    out = pd.DataFrame(rows, columns=COVARIATION_COLUMNS)
    out["covaries"] = out["covaries"].astype("boolean")
    return out


def term_spread(long_ann: pd.DataFrame, groups: pd.Series, ann_types: List[str], min_term_size: int = 2,
                exclude_global_maps: bool = True, max_term_fraction: Optional[float] = 0.25,
                n_random: int = N_RANDOM, seed: int = 0) -> pd.DataFrame:
    """``SPREAD_COLUMNS`` over the non-noise grouped features of ``groups`` (counting units), with the
    enrichment test's term filters (``tools.explorer_bundle.enrichment.term_feature_pairs``).
    ``n_groups_random``: median groups spanned by random sets drawn from the grouped features carrying a
    term of the same type, with the term's number of grouped features per data type."""
    from tools.explorer_bundle.enrichment import term_feature_pairs
    real = groups[~groups.map(is_noise_label)]
    rng = np.random.default_rng(seed)
    frames = []
    for at in ann_types:
        pairs = term_feature_pairs(long_ann, at, real, min_term_size, exclude_global_maps, max_term_fraction)
        if pairs.empty:
            continue
        feats = pairs.drop_duplicates("feature_id")
        codes = pd.Series(pd.factorize(feats["group"])[0], index=feats["feature_id"].to_numpy())
        pools = {d: codes[g["feature_id"].to_numpy()].to_numpy() for d, g in feats.groupby("dtype")}
        counts = pairs.groupby(["term_id", "group"])["feature_id"].nunique().rename("k").reset_index()
        total = counts.groupby("term_id")["k"].transform("sum")
        best = counts.assign(share=counts["k"] / total).sort_values(["term_id", "k", "group"],
                                                                     ascending=[True, False, True]) \
            .drop_duplicates("term_id").set_index("term_id")
        n_groups = counts.groupby("term_id").size()
        comp_of = pairs.drop_duplicates(["term_id", "feature_id"]).groupby(["term_id", "dtype"]).size()
        cache: Dict[tuple, float] = {}
        rand = {}
        for tid in best.index:
            comp = tuple(sorted((d, int(k)) for d, k in comp_of.loc[tid].items()))
            if comp not in cache:
                sets = np.concatenate([np.stack([rng.choice(pools[d], k, replace=False) for _ in range(n_random)])
                                       for d, k in comp], axis=1)
                s = np.sort(sets, axis=1)
                cache[comp] = float(np.median((np.diff(s, axis=1) != 0).sum(axis=1) + 1))
            rand[tid] = cache[comp]
        frames.append(pd.DataFrame({"ann_type": at, "term_id": best.index, "concentration": best["share"].to_numpy(),
                                    "top_group": best["group"].to_numpy(),
                                    "n_groups": n_groups.reindex(best.index).to_numpy(),
                                    "n_groups_random": pd.Series(rand).reindex(best.index).to_numpy()}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=SPREAD_COLUMNS)


def covariation_summary(cov: pd.DataFrame, terms: pd.DataFrame) -> Dict[str, dict]:
    """Manifest entry per annotation type: terms scored, terms that co-vary more than random, and the
    same for terms whose features span data types. ``terms``: ``entity_id, n_dtypes``."""
    t = terms.set_index("entity_id")
    c = cov.assign(ann_type=cov["entity_id"].str.split("::").str[0],
                   spans=t["n_dtypes"].reindex(cov["entity_id"]).fillna(0).to_numpy() > 1,
                   covaries=cov["covaries"].fillna(False).astype(bool))
    out = {}
    for at, g in c.groupby("ann_type", sort=True):
        out[at] = {"n_scored": int(len(g)), "n_covary": int(g["covaries"].sum()),
                   "n_spanning": int(g["spans"].sum()), "n_spanning_covary": int((g["spans"] & g["covaries"]).sum())}
    return out
