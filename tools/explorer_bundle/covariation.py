"""Do Knowledge Groups (annotation terms) co-vary in the data?

``term_covariation`` - the coherence test: do all of a term's features rise and fall together across
samples? It uses every feature of the term, grouped or not, and never the Data Groups, so it does not depend
on the grouping method. (Whether a term's grouped features are concentrated in one Data Group is the
enrichment test, ``tools.explorer_bundle.enrichment``.) A term's coherence is the mean Pearson correlation between
the z-profiles of its members across samples (the same measure as a Data Group's coherence). Its null:
random sets of features with the same number of each data type, drawn from the features annotated with
the same annotation type, so a term stands out only when its members co-vary more than features of its
kind in general (e.g. metabolic genes that respond together). The p-value is the share of random sets at
least as coherent, ``(1 + r) / (1 + n)`` for ``r`` of ``n`` random sets (Phipson & Smyth 2010). Random
sets are drawn ``N_RANDOM`` at a time and, while fewer than ``MIN_EXCEED`` of them reach the term, ten
times as many, up to ``MAX_RANDOM`` (sequential Monte Carlo, Besag & Clifford 1991): resolution is spent
on the terms that need it. One null per (annotation type, composition) is shared by its terms.
Benjamini-Hochberg runs within each annotation type over distinct feature sets: terms with identical
scored features (e.g. reactions assigned through one EC number, ``member_set``) are one test and share
its result. The correlation is signed: members that move in opposite directions cancel, so a term split
into two opposite camps scores low even though it responds (its set test and profile show that). Small
terms have wide nulls, so they need high coherence to pass; large terms pass at small correlations
(``SIZE_BANDS`` splits shares by size).

Counting units: the caller passes one representative feature per compound.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from tools.explorer_bundle.knowledge import dtype_of
from tools.explorer_bundle.stats import bh_adjust

N_RANDOM = 1000             # random sets drawn first per (annotation type, composition)
MAX_RANDOM = 100_000        # most random sets drawn for one composition
MIN_EXCEED = 10             # draw more random sets while fewer than this many reach a term
DISPLAY_PERCENTILE = 95     # the random range drawn in the explorer: median to this percentile
_CHUNK_VALUES = 4_000_000   # random sets are evaluated in chunks of at most this many matrix values
_TABLE_CELLS = 32_000_000   # Floyd's sampler marks drawn features in a sets x pool table of at most this size

COVARIATION_COLUMNS = ["entity_id", "n_scored", "coherence", "coherence_random", "coherence_random_95",
                       "coherence_n_random", "coherence_p", "coherence_padj", "member_set", "n_same_members"]
# term sizes (features scored) the shares are split by: (label, smallest, largest)
SIZE_BANDS = [("≤5 features", 1, 5), ("6–20 features", 6, 20), (">20 features", 21, None)]


def size_band(n: int) -> str:
    """The ``SIZE_BANDS`` label of a term with ``n`` scored features."""
    return next(label for label, lo, hi in SIZE_BANDS if n >= lo and (hi is None or n <= hi))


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
    s = U.sum(axis=1, dtype=float)
    return ((s * s).sum(axis=1) - m) / (m * (m - 1))


def _with_replacement(rng: np.random.Generator, P: int, k: int, n: int) -> np.ndarray:
    """``n`` x ``k`` positions in ``range(P)``, distinct within each row, for ``k * k <= P`` (repeats are
    rare): draw with replacement and redraw the rows that repeat (rejection keeps each subset equally likely)."""
    idx = rng.integers(0, P, size=(n, k))
    rows = np.arange(n)
    while k > 1 and len(rows):
        srt = np.sort(idx[rows], axis=1)
        rows = rows[(srt[:, 1:] == srt[:, :-1]).any(axis=1)]
        idx[rows] = rng.integers(0, P, size=(len(rows), k))
    return idx


def _floyd(rng: np.random.Generator, P: int, k: int, n: int):
    """Floyd's algorithm for ``n`` uniform random ``k``-subsets of ``range(P)``, every row of a batch at once:
    yields ``(first row of the batch, step, positions)``, one new position per row at each of the ``k``
    steps. Linear in ``k``, for subsets too large to redraw."""
    batch = max(1, min(n, _TABLE_CELLS // P))
    for start in range(0, n, batch):
        m = min(batch, n - start)
        taken = np.zeros(m * P, dtype=bool)          # row r, position t at r * P + t
        base = np.arange(m, dtype=np.int64) * P
        for i, j in enumerate(range(P - k, P)):
            t = rng.integers(0, j + 1, size=m)
            t = np.where(taken[base + t], j, t)
            taken[base + t] = True
            yield start, i, t


def _sample(rng: np.random.Generator, pool: np.ndarray, k: int, n: int) -> np.ndarray:
    """``n`` x ``k`` draws without replacement from ``pool`` (each row a uniform random subset)."""
    P = len(pool)
    if k * k <= P:
        return pool[_with_replacement(rng, P, k, n)]
    out = np.empty((n, k), dtype=pool.dtype)
    for start, i, t in _floyd(rng, P, k, n):
        out[start:start + len(t), i] = pool[t]
    return out


def _draw(rng: np.random.Generator, pools: Dict[str, np.ndarray], comp: Tuple[Tuple[str, int], ...],
          n_sets: int) -> np.ndarray:
    """``n_sets`` x m pool values: ``k`` drawn without replacement from ``pools[d]`` for each ``(d, k)`` of
    ``comp``."""
    return np.concatenate([_sample(rng, pools[d], k, n_sets) for d, k in comp], axis=1)


def _random_sums(U: np.ndarray, rng: np.random.Generator, pool: np.ndarray, k: int, n: int) -> np.ndarray:
    """``n`` x samples: the sum of the rows ``U[pool]`` of each of ``n`` random ``k``-subsets of ``pool``."""
    P, out = len(pool), np.zeros((n, U.shape[1]), dtype=U.dtype)
    if k * k <= P:
        step = max(1, _CHUNK_VALUES // (k * U.shape[1]))
        for start in range(0, n, step):
            m = min(step, n - start)
            out[start:start + m] = U[pool[_with_replacement(rng, P, k, m)]].sum(axis=1)
        return out
    for start, _, t in _floyd(rng, P, k, n):
        out[start:start + len(t)] += U[pool[t]]
    return out


def _random_coherence(U: np.ndarray, rng, pools, comp, n_sets: int) -> np.ndarray:
    """Sorted mean pairwise correlations of ``n_sets`` random sets of composition ``comp``."""
    m = sum(k for _, k in comp)
    s = sum(_random_sums(U, rng, pools[d], k, n_sets) for d, k in comp).astype(float)
    return np.sort(((s * s).sum(axis=1) - m) / (m * (m - 1)))


def term_covariation(z: pd.DataFrame, pairs: pd.DataFrame, min_size: int = 3, n_random: int = N_RANDOM,
                     max_random: int = MAX_RANDOM, seed: int = 0) -> pd.DataFrame:
    """``COVARIATION_COLUMNS`` for every term of ``pairs`` (``entity_id = ann_type::term_id, feature_id``,
    counting units) with at least ``min_size`` features in ``z`` (features x samples z-scores).

    Random sets come from the features of ``pairs`` with the term's annotation type, drawn per data type;
    a term whose data type has fewer annotated features than it needs is not scored. ``coherence_n_random``:
    random sets behind the term's ``coherence_p``. ``member_set``: the first term (by entity_id) of the annotation type
    scored on exactly the same features, the term itself if none; ``n_same_members``: how many scored terms
    share those features. ``coherence_padj``: BH within the annotation type over distinct feature sets."""
    sub = pairs[pairs["feature_id"].isin(z.index)].drop_duplicates()
    if sub.empty:
        return pd.DataFrame(columns=COVARIATION_COLUMNS)
    row_of = pd.Series(np.arange(len(z)), index=z.index)
    U = unit_rows(z.to_numpy(dtype=float)).astype(np.float32)   # sums of many rows: float32 is ample
    sub = sub.assign(row=row_of.reindex(sub["feature_id"]).to_numpy(), dtype=dtype_of(sub["feature_id"]),
                     ann_type=sub["entity_id"].str.split("::").str[0])
    rng = np.random.default_rng(seed)
    rows = []
    for at, at_sub in sub.groupby("ann_type", sort=True):
        feats = at_sub.drop_duplicates("row")
        pools = {d: np.sort(g["row"].to_numpy()) for d, g in feats.groupby("dtype")}
        cache: Dict[tuple, np.ndarray] = {}     # composition -> sorted random coherences
        first_with: Dict[tuple, str] = {}       # scored features -> first term scored on them
        for eid, t in at_sub.groupby("entity_id", sort=True):
            if len(t) < min_size:
                continue
            counts = t["dtype"].value_counts()
            comp = tuple(sorted((d, int(k)) for d, k in counts.items()))
            if any(k > len(pools[d]) - 1 for d, k in comp):   # the term is (nearly) its whole background
                continue
            if comp not in cache:
                cache[comp] = _random_coherence(U, rng, pools, comp, n_random)
            obs = float(mean_correlation(U[t["row"].to_numpy()][None])[0])
            null = cache[comp]
            reach = len(null) - int(np.searchsorted(null, obs, side="left"))
            while reach < MIN_EXCEED and len(null) < max_random:
                more = _random_coherence(U, rng, pools, comp, min(9 * len(null), max_random - len(null)))
                null = cache[comp] = np.sort(np.concatenate([null, more]))
                reach = len(null) - int(np.searchsorted(null, obs, side="left"))
            members = tuple(np.sort(t["row"].to_numpy()))
            rows.append((eid, len(t), obs, float(np.median(null)), float(np.percentile(null, DISPLAY_PERCENTILE)),
                         len(null), (1 + reach) / (1 + len(null)), np.nan, first_with.setdefault(members, eid)))
    out = pd.DataFrame(rows, columns=COVARIATION_COLUMNS[:-1])
    out["n_same_members"] = out.groupby("member_set")["entity_id"].transform("size").astype(int)
    sets = out[out["entity_id"] == out["member_set"]]
    at_of = sets["entity_id"].str.split("::").str[0]
    padj = pd.concat([pd.Series(bh_adjust(g["coherence_p"].to_numpy()), index=g["entity_id"].to_numpy())
                      for _, g in sets.groupby(at_of)]) if len(sets) else pd.Series(dtype=float)
    out["coherence_padj"] = out["member_set"].map(padj)
    return out[COVARIATION_COLUMNS]
