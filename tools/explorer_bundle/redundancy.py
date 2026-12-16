"""Redundant mass-spectrometry features: one compound measured as several features.

* ``compound_units`` - features that share a compound key (planar InChIKey of the best library
  match) measure the same compound, typically in several chromatography/polarity modes. One
  representative counts for set tests and Knowledge Group coherence: the best library
  score, ties broken by the higher mean log abundance, then by feature ID (label-free). The
  other features keep their own rows everywhere else, marked ``duplicate_of``.
* ``adduct_flags`` - within one chromatography/polarity block, two features that co-elute
  (retention time difference <= ``rt_tol``), are strongly correlated across samples
  (r >= ``min_r``) and differ in m/z by a known adduct, isotope, neutral-loss or dimer relation
  (<= ``ppm`` of the larger m/z) are probably one compound. The derived feature (the heavier
  isotope or adduct, the lighter in-source fragment, the dimer) is flagged as a likely
  adduct/isotope of the other. Flags are descriptive; features are not removed.

MS feature IDs are ``mx_<id>_<chromatography>_<polarity>`` (e.g. ``mx_36101_hilic_pos``).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from tools.annotation_types import MISSING_TOKENS

PROTON = 1.007276
# (mass difference between the two m/z values, label, derived feature: "heavier" | "lighter")
COMMON_RELATIONS: List[Tuple[float, str, str]] = [
    (1.003355, "13C isotope", "heavier"),
    (2.006710, "13C2 isotope", "heavier"),
    (18.010565, "in-source water loss", "lighter"),
    (17.026549, "in-source ammonia loss / [M+NH4]+ vs [M+H]+", "lighter"),
]
POSITIVE_RELATIONS: List[Tuple[float, str, str]] = [
    (21.981943, "[M+Na]+ vs [M+H]+", "heavier"),
    (37.955882, "[M+K]+ vs [M+H]+", "heavier"),
    (15.974613, "[M+K]+ vs [M+Na]+", "heavier"),
]
NEGATIVE_RELATIONS: List[Tuple[float, str, str]] = [
    (35.976678, "[M+Cl]- vs [M-H]-", "heavier"),
    (46.005479, "[M+HCOO]- vs [M-H]-", "heavier"),
    (60.021129, "[M+CH3COO]- vs [M-H]-", "heavier"),
    (21.981943, "[M+Na-2H]- vs [M-H]-", "heavier"),
]


def ms_block(feature_ids) -> np.ndarray:
    """Chromatography/polarity block of MS feature IDs (``''`` when absent)."""
    parts = pd.Index(feature_ids).astype(str).str.split("_")
    return np.array(["_".join(p[2:]) if len(p) > 2 else "" for p in parts], dtype=object)


def _polarity(block: str) -> Optional[str]:
    b = block.lower()
    if b.endswith("pos") or "positive" in b:
        return "pos"
    if b.endswith("neg") or "negative" in b:
        return "neg"
    return None


def compound_units(feature_ids, compound_key: pd.Series, library_score: Optional[pd.Series] = None,
                   mean_abundance: Optional[pd.Series] = None) -> pd.DataFrame:
    """``feature_id, compound_key, representative, duplicate_of`` for ``feature_ids``.

    Features without a compound key are their own unit (``representative`` True)."""
    ids = pd.Index(map(str, feature_ids), name="feature_id")
    key = compound_key.reindex(ids).fillna("").astype(str).str.strip()
    out = pd.DataFrame({"compound_key": key.to_numpy()}, index=ids)
    out["representative"] = True
    out["duplicate_of"] = ""
    keyed = out[out["compound_key"] != ""]
    if keyed.empty:
        return out.reset_index()
    score = (library_score.reindex(keyed.index) if library_score is not None else pd.Series(np.nan, keyed.index))
    abund = (mean_abundance.reindex(keyed.index) if mean_abundance is not None else pd.Series(np.nan, keyed.index))
    rank = pd.DataFrame({"key": keyed["compound_key"], "score": pd.to_numeric(score, errors="coerce").fillna(-np.inf),
                         "abund": pd.to_numeric(abund, errors="coerce").fillna(-np.inf),
                         "fid": keyed.index}, index=keyed.index)
    rank = rank.sort_values(["key", "score", "abund", "fid"], ascending=[True, False, False, True])
    rep = rank.groupby("key", sort=False)["fid"].transform("first")
    dup = rank.index[rank["fid"] != rep]
    out.loc[dup, "representative"] = False
    out.loc[dup, "duplicate_of"] = rep.loc[dup].to_numpy()
    return out.reset_index()


def units_from_annotation_table(annotations: pd.DataFrame, feature_ids, dataset_names,
                                mean_abundance: Optional[pd.Series] = None) -> pd.DataFrame:
    """:func:`compound_units` from the ``<ds>_compound_key`` / ``<ds>_library_score`` columns of
    ``feature_annotation_table`` (indexed by, or with a column, ``feature_id``)."""
    ann = annotations.set_index("feature_id") if "feature_id" in annotations.columns else annotations
    ann.index = ann.index.astype(str)
    keys = pd.Series("", index=ann.index, dtype=object)
    scores = pd.Series(np.nan, index=ann.index)
    for ds in dataset_names:
        kc, sc = f"{ds}_compound_key", f"{ds}_library_score"
        if kc in ann.columns:
            v = ann[kc].astype(str).where(ann[kc].notna(), "")
            v = v.where(~v.str.strip().str.lower().isin(MISSING_TOKENS), "")
            keys = keys.where(keys != "", v)
        if sc in ann.columns:
            scores = scores.fillna(pd.to_numeric(ann[sc], errors="coerce"))
    return compound_units(feature_ids, keys, scores, mean_abundance)


ADDUCT_COLUMNS = ["feature_id", "adduct_of", "adduct_relation", "adduct_r", "adduct_ppm"]


def adduct_flags(mz: pd.Series, rt: pd.Series, log_data: pd.DataFrame, rt_tol: float = 0.1, ppm: float = 10.0,
                 min_r: float = 0.9) -> pd.DataFrame:
    """Likely adduct/isotope/in-source-fragment relations among MS features (see module doc).

    ``mz``/``rt`` are indexed by feature ID; ``log_data`` holds the features' log abundances
    (features x samples). One row per flagged (derived) feature: its best partner (highest r)."""
    ids = pd.Index(mz.dropna().index.astype(str)).intersection(rt.dropna().index.astype(str)) \
        .intersection(log_data.index.astype(str))
    if len(ids) < 2:
        return pd.DataFrame(columns=ADDUCT_COLUMNS)
    m = pd.to_numeric(mz.reindex(ids), errors="coerce").to_numpy(float)
    t = pd.to_numeric(rt.reindex(ids), errors="coerce").to_numpy(float)
    Y = log_data.reindex(ids).to_numpy(float)
    Yc = Y - np.nanmean(Y, axis=1, keepdims=True)
    Yc = np.nan_to_num(Yc)
    norm = np.linalg.norm(Yc, axis=1)
    blocks = ms_block(ids)
    found: Dict[int, Tuple[int, str, float, float]] = {}
    for b in np.unique(blocks):
        pol = _polarity(b)
        rel = COMMON_RELATIONS + (POSITIVE_RELATIONS if pol != "neg" else []) + \
            (NEGATIVE_RELATIONS if pol != "pos" else [])
        idx = np.flatnonzero(blocks == b)
        idx = idx[np.argsort(t[idx], kind="stable")]
        tb = t[idx]
        for a_pos, i in enumerate(idx):
            hi = np.searchsorted(tb, tb[a_pos] + rt_tol, side="right")
            for j in idx[a_pos + 1:hi]:
                light, heavy = (i, j) if m[i] <= m[j] else (j, i)
                d = m[heavy] - m[light]
                tol = m[heavy] * ppm * 1e-6
                h_ion = PROTON if pol != "neg" else -PROTON
                # (label, derived side, m/z error in ppm)
                labels = [(lab, der, abs(d - delta) / m[heavy] * 1e6) for delta, lab, der in rel
                          if abs(d - delta) <= tol]
                dimer_err = abs(m[heavy] - (2 * m[light] - h_ion))
                if dimer_err <= tol:
                    labels.append(("dimer [2M±H] vs [M±H]", "heavier", dimer_err / m[heavy] * 1e6))
                if not labels or norm[i] == 0 or norm[j] == 0:
                    continue
                r = float(Yc[i] @ Yc[j] / (norm[i] * norm[j]))
                if r < min_r:
                    continue
                lab, der, err = min(labels, key=lambda x: x[2])
                derived, parent = (heavy, light) if der == "heavier" else (light, heavy)
                if derived not in found or r > found[derived][2]:
                    found[derived] = (parent, lab, r, err)
    if not found:
        return pd.DataFrame(columns=ADDUCT_COLUMNS)
    rows = [{"feature_id": ids[k], "adduct_of": ids[v[0]], "adduct_relation": v[1], "adduct_r": v[2],
             "adduct_ppm": v[3]} for k, v in found.items()]
    return pd.DataFrame(rows, columns=ADDUCT_COLUMNS).sort_values("feature_id").reset_index(drop=True)
