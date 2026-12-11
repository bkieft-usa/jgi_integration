"""Bait -> co-varying features (question 4), computed live from the integrated z-scores.

A bait is a knowledge-driven term of any annotation type (pathway, module, reaction, KO, EC,
compound class, ...), a data-driven group, or one feature. Its profile is the feature's own
z-profile or, for a term or group, the eigengene (first principal component) of its members'
z-profiles, signed to follow the members' mean. Every integrated feature of every data type is ranked by its Pearson correlation
with that profile ("guilt by association"); the user then filters to unannotated features.

Nothing is tested. For a term (or group) bait, a leave-one-out yardstick says how strongly a real member
co-varies with the rest: each member's correlation with the eigengene of the *other* members
("held-out r"), that eigengene signed to follow the bait's own profile. Its median is the bar a candidate has to reach to look like a member, and the
AUROC of held-out members against every non-member says whether the term's members co-vary at
all (0.5: a member is no closer to the rest of its term than any other feature is).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from tools.explorer_bundle.stats import eigengene, row_correlation

MAX_HELD_OUT = 300   # members used for the leave-one-out yardstick (a seeded sample of larger terms)
WEAK_AUROC = 0.6     # below this, a term's members barely co-vary and its candidates are unreliable


@dataclass
class Bait:
    kind: str                   # "term" | "group" | "feature"
    key: str                    # entity_id (``ann_type::term_id``), group or feature ID
    profile: np.ndarray         # over the columns of the z matrix (samples, or conditions for unpaired runs)
    members: List[str]          # features that define the profile
    var_explained: float        # share of the members' variance the eigengene explains (nan for a feature)


def feature_bait(z: pd.DataFrame, fid: str) -> Optional[Bait]:
    if fid not in z.index:
        return None
    v = np.nan_to_num(z.loc[fid].to_numpy(dtype=float))
    return Bait("feature", fid, v, [fid], np.nan)


def set_bait(z: pd.DataFrame, key: str, members: Iterable[str], kind: str = "term") -> Optional[Bait]:
    """A term (``kind="term"``, ``key`` = entity_id) or data-driven group (``kind="group"``) bait.
    ``members``: its features (the caller removes duplicate measurements of one compound)."""
    ids = [m for m in dict.fromkeys(members) if m in z.index]
    if not ids:
        return None
    e, ve = eigengene(z.loc[ids].to_numpy(dtype=float))
    return Bait(kind, key, e, ids, ve)


def _score(r: np.ndarray, absolute: bool) -> np.ndarray:
    return np.abs(r) if absolute else r


def rank_against_profile(z: pd.DataFrame, profile: np.ndarray, absolute: bool = False) -> pd.DataFrame:
    """Every feature of ``z`` scored against ``profile``: ``feature_id, r, rank, percentile`` sorted
    best first. ``absolute`` ranks by |r| (anti-correlated features count as co-varying)."""
    r = row_correlation(z.to_numpy(dtype=float), np.asarray(profile, dtype=float))
    score = _score(r, absolute)
    s = pd.Series(score, index=z.index).fillna(-np.inf)
    order = s.sort_values(ascending=False, kind="stable").index
    n = len(order)
    out = pd.DataFrame({"feature_id": order, "r": pd.Series(r, index=z.index).reindex(order).to_numpy()})
    out["rank"] = np.arange(1, n + 1)
    out["percentile"] = 100.0 * (n - out["rank"]) / max(n - 1, 1)   # share of features scoring lower
    return out


def held_out_members(z: pd.DataFrame, members: List[str], reference: np.ndarray, background: np.ndarray,
                     absolute: bool = False, cap: int = MAX_HELD_OUT, seed: int = 0) -> Dict:
    """Leave-one-out yardstick of a term or group: each member's r with the eigengene of the other members.

    ``reference``: the bait's profile (the eigengene of all members). Each leave-one-out eigengene is
    signed to correlate positively with it: an eigengene's own sign follows its members' mean, which
    flips when a term holds two anti-correlated camps and one member is left out, and would make every
    member look anti-correlated with its term. ``background``: the scores (r, or |r| when ``absolute``)
    of every non-member against ``reference``. Returns ``n_used``, ``held_out`` (the members' scores),
    ``median`` and ``auroc`` (held-out members vs background); ``median``/``auroc`` are nan for sets
    with fewer than two members."""
    ids = [m for m in members if m in z.index]
    out = {"n_used": 0, "held_out": pd.Series(dtype=float), "median": np.nan, "auroc": np.nan}
    if len(ids) < 2:
        return out
    use = ids
    if len(ids) > cap:
        use = list(np.random.default_rng(seed).choice(ids, size=cap, replace=False))
    Z = np.nan_to_num(z.loc[ids].to_numpy(dtype=float))
    ref = np.asarray(reference, dtype=float)
    pos = {m: i for i, m in enumerate(ids)}
    scores = {}
    for m in use:
        i = pos[m]
        e, _ = eigengene(np.delete(Z, i, axis=0))
        if np.corrcoef(e, ref)[0, 1] < 0:
            e = -e
        scores[m] = float(_score(row_correlation(Z[i:i + 1], e), absolute)[0])
    held = pd.Series(scores).dropna()
    bg = np.asarray(background, dtype=float)
    bg = bg[np.isfinite(bg)]
    out.update(n_used=len(held), held_out=held, median=float(held.median()) if len(held) else np.nan)
    if len(held) and len(bg):
        ranks = rankdata(np.concatenate([held.to_numpy(), bg]))
        n1, n0 = len(held), len(bg)
        out["auroc"] = float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return out
