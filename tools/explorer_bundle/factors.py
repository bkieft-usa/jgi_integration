"""What the shared latent factors mean (MOFA+ outputs of the ``latent_factors`` stage).

* Factor vs design: one GLS fit per factor with the design and that factor's own REML
  within-block correlation; ordinary (unmoderated) t/F tests with between-within degrees of
  freedom (Schluchter & Elashoff 1990); BH across factors within each comparison.
* Variance of each factor explained by the design: full-model R2, the unique share of each
  model term with its interactions (hierarchical drop-one), and the share of the block (e.g.
  culture) beyond the design.
* Terms: camera (Wu & Smyth 2012) with the standardized factor weights as the feature statistic
  and the same small fixed inter-feature correlation as the term tests. One scope per term: a term
  spanning the data types where the factor is active is tested jointly across them (paired runs,
  each data type's weights centred and scaled first); every other term in each active data type
  where it has enough members. "Up" = the term loads positively on the factor. BH within each
  factor and annotation type.
* Data-driven groups: descriptive only (correlation of the group's eigengene with the factor
  scores, and the members' mean standardized weight). Groups and factors are both built from the
  features' co-variation, so the members' weights are strongly correlated and a camera p-value
  would have no clear null.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from tools import design as dz
from tools.explorer_bundle import settests as stt
from tools.explorer_bundle import stats as st
from tools.explorer_bundle.load import LatentFactorData

log = logging.getLogger(__name__)

FACTOR_TESTS = {"t": "GLS t", "F": "GLS F"}
JOINT = "joint"


def term_of(coef_name: str) -> str:
    """Model term of a coefficient: ``treatment[pH9]:timeofday[PM]`` -> ``treatment × timeofday``."""
    return " × ".join(part.split("[", 1)[0] for part in coef_name.split(":"))


def _ss_res(y: np.ndarray, M: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(M, y, rcond=None)
    r = y - M @ beta
    return float(r @ r)


def design_r2(y: np.ndarray, X: np.ndarray, coef_names: List[str], block: Optional[np.ndarray]) -> Dict[str, float]:
    """Descriptive (OLS) shares of a factor's variance: the full design, each model term's unique
    share, and the block beyond the design. A term's share is hierarchical: dropping a factor also
    drops the interactions that contain it (a main effect without its interactions is not well
    defined), and the label says so."""
    y = y - y.mean()
    ss_tot = float(y @ y)
    if ss_tot <= 0:
        return {}
    full = _ss_res(y, X)
    out = {"design (all terms)": 1 - full / ss_tot}
    terms = [term_of(c) for c in coef_names]
    for t in dict.fromkeys(terms[1:]):
        parts = set(t.split(" × "))
        drop = {tt for tt in terms[1:] if parts <= set(tt.split(" × "))}
        keep = [i for i, tt in enumerate(terms) if tt not in drop]
        label = f"{t} (with its interactions)" if len(drop) > 1 else t
        out[label] = (_ss_res(y, X[:, keep]) - full) / ss_tot
    if block is not None:
        B = pd.get_dummies(pd.Series(np.asarray(block).astype(str))).to_numpy(float)
        out["block"] = (full - _ss_res(y, np.hstack([X, B]))) / ss_tot
    return out


def factor_design_tests(lf: LatentFactorData, spec: dz.DesignSpec, sample_meta: pd.DataFrame):
    """Associations of every factor with every design comparison.

    Returns ``(associations rows, design R2 long table, summary dict)``."""
    present = set(lf.factors.index.astype(str))
    samples = [s for s in sample_meta.index.astype(str) if s in present]
    design = dz.build_model(spec, sample_meta, samples)
    X, block = design.X, design.block_ids
    Y = lf.factors.loc[design.sample_ids].to_numpy(float).T          # factors x samples
    names = list(lf.factors.columns)
    rho = np.zeros(len(names))
    if block is not None:
        _, rho = st.duplicate_correlation(Y, X, block)
    fits = [st.lm_fit(Y[k:k + 1], X, block=block, correlation=float(rho[k])) for k in range(len(names))]
    df_b, df_w, between = st.between_within_df(X, block)
    unit = design.block_label() or "sample"
    rows = []
    for c in design.comparisons:
        df = st.contrast_df(c.L, between, df_b, df_w)
        for k, f in enumerate(names):
            eff, stat, p = st.unmoderated_contrast_test(fits[k], c.L, df)
            rows.append({"entity_type": "factor", "entity_id": f, "variable": c.variable, "contrast": c.label,
                         "test": FACTOR_TESTS[c.kind], "statistic": float(stat[0]), "effect": float(eff[0]),
                         "p": float(p[0]), "n": int(design.n), "unit": unit, "dtype": JOINT})
    assoc = pd.DataFrame(rows)
    if not assoc.empty:
        assoc = assoc[assoc["p"].notna()].copy()
        assoc["padj"] = assoc.groupby(["variable", "contrast"])["p"].transform(lambda p: st.bh_adjust(p.to_numpy()))
    r2_rows = []
    for k, f in enumerate(names):
        for term, val in design_r2(Y[k], X, design.coef_names, block).items():
            r2_rows.append({"factor": f, "term": term, "r2": float(max(val, 0.0))})
    summary = {"n_samples": int(design.n), "unit": unit, "df_between": int(df_b), "df_within": int(df_w),
               "block_correlation": {f: round(float(r), 3) for f, r in zip(names, rho)} if block is not None else None}
    return assoc, pd.DataFrame(r2_rows, columns=["factor", "term", "r2"]), summary


def weights_long(lf: LatentFactorData) -> pd.DataFrame:
    """``feature_id, dtype, factor, weight, weight_std, rank`` (rank 1 = largest |weight| in its data
    type and factor)."""
    parts = []
    for ds, W in lf.weights.items():
        for f in W.columns:
            w = W[f].astype(float)
            sd = float(w.std(ddof=1)) or 1.0
            parts.append(pd.DataFrame({"feature_id": W.index.astype(str), "dtype": ds, "factor": f,
                                       "weight": w.to_numpy(), "weight_std": (w / sd).to_numpy(),
                                       "rank": w.abs().rank(ascending=False, method="first").astype(int).to_numpy()}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["feature_id", "dtype", "factor", "weight", "weight_std", "rank"])


def _rows_by_set(pairs: pd.DataFrame, row_of: pd.Series, min_size: int) -> Dict[str, np.ndarray]:
    r = row_of.reindex(pairs["feature_id"]).to_numpy(dtype=float)
    ok = np.isfinite(r)
    ids, r = pairs["entity_id"].to_numpy()[ok], r[ok].astype(int)
    out: Dict[str, List[int]] = {}
    for i, k in zip(ids, r):
        out.setdefault(i, []).append(k)
    return {k: np.unique(v) for k, v in out.items() if len(set(v)) >= min_size}


def active_views(lf: LatentFactorData) -> Dict[str, List[str]]:
    """Data types in which each factor is active: it explains at least ``shared_min_r2`` of their
    variance (the threshold that classifies factors as shared or specific), or, if it reaches that in
    none, the data type where it explains most (the one its class names). Weights in other data types
    are near zero, and standardizing them would turn noise into apparent loadings."""
    from tools import latent_factors as lfs
    thr = float(lf.info.get("settings", {}).get("shared_min_r2", lfs.DEFAULTS["shared_min_r2"]))
    views = [ds for ds in lf.weights if lf.variance is not None and ds in lf.variance.columns]
    out = {}
    for f in lf.factors.columns:
        r2 = lf.variance.loc[f, views].astype(float) if views else pd.Series(dtype=float)
        on = [ds for ds in views if r2[ds] >= thr]
        out[f] = on or ([str(r2.idxmax())] if len(r2) else [])
    return out


def factor_set_tests(lf: LatentFactorData, set_pairs: Dict[str, pd.DataFrame], min_size: int,
                     joint: bool) -> pd.DataFrame:
    """camera of every term on every factor's weights, with one scope per term: jointly across the data
    types where the factor is active (``active_views``) when ``joint``, the factor is active in more than
    one and the term spans them (each data type's weights centred and scaled first); otherwise in each
    active data type.

    ``set_pairs``: ``{"term": DataFrame(entity_id, feature_id)}`` restricted to counting units. Groups
    are described by ``factor_group_table`` instead."""
    cols = ["factor", "entity_type", "entity_id", "dtype", "n", "statistic", "direction", "effect", "p"]
    per_view = {ds: pd.Index(W.index.astype(str)) for ds, W in lf.weights.items() if len(W) >= 3}
    if not per_view:
        return pd.DataFrame(columns=cols)
    out = []
    active = active_views(lf)
    for f in lf.factors.columns:
        views = {ds: feats for ds, feats in per_view.items() if ds in active[f]}
        stats_by_view = {}
        for ds, feats in views.items():
            w = lf.weights[ds][f].to_numpy(float)
            stats_by_view[ds] = w / (w.std(ddof=1) or 1.0)
        tested_jointly: Dict[str, set] = {kind: set() for kind in set_pairs}
        if joint and len(views) > 1:
            feats_all = pd.Index(np.concatenate([np.asarray(v) for v in views.values()]))
            stat_all = np.concatenate([stt.standardize_by_type(stats_by_view[ds]) for ds in views])
            row_of = pd.Series(np.arange(len(feats_all)), index=feats_all)
            dtype_of = pd.Series([i.split("_", 1)[0] for i in feats_all])
            for kind, pairs in set_pairs.items():
                sets = {k: v for k, v in _rows_by_set(pairs, row_of, min_size).items()
                        if dtype_of.iloc[v].nunique() > 1}
                tested_jointly[kind] = set(sets)
                for eid, r in stt.camera(stat_all, sets).items():
                    out.append([f, kind, eid, JOINT, r.n, r.statistic, r.direction,
                                float(stat_all[sets[eid]].mean()), r.p])
        for ds, feats in views.items():
            row_of = pd.Series(np.arange(len(feats)), index=feats)
            for kind, pairs in set_pairs.items():
                sets = {k: v for k, v in _rows_by_set(pairs, row_of, min_size).items()
                        if k not in tested_jointly[kind]}
                for eid, r in stt.camera(stats_by_view[ds], sets).items():
                    out.append([f, kind, eid, ds, r.n, r.statistic, r.direction,
                                float(stats_by_view[ds][sets[eid]].mean()), r.p])
    tab = pd.DataFrame(out, columns=cols)
    if tab.empty:
        return tab
    family = np.where(tab["entity_type"] == "term", tab["entity_id"].str.split("::").str[0], "group")
    tab["padj"] = tab.assign(_family=family).groupby(["factor", "_family"])["p"].transform(
        lambda p: st.bh_adjust(p.to_numpy()))
    return tab


def factor_group_table(lf: LatentFactorData, eigengenes: pd.DataFrame, group_pairs: pd.DataFrame,
                       min_size: int) -> pd.DataFrame:
    """How each data-driven group lines up with each factor, descriptively: ``r``, the correlation
    of the group's eigengene with the factor scores across samples, and ``effect``, the members' mean
    standardized weight in the data types where the factor is active. ``dtype`` is ``joint`` when the
    members span several of those data types. No p-value (see the module notes)."""
    cols = ["factor", "entity_id", "dtype", "n", "r", "effect"]
    if eigengenes.empty or group_pairs.empty:
        return pd.DataFrame(columns=cols)
    samples = [s for s in lf.factors.index.astype(str) if s in set(eigengenes.columns.astype(str))]
    E = eigengenes.reindex(columns=samples).to_numpy(float)
    F = lf.factors.set_axis(lf.factors.index.astype(str)).loc[samples]
    members = group_pairs.groupby("entity_id")["feature_id"].apply(list)
    active = active_views(lf)
    out = []
    for f in lf.factors.columns:
        std = pd.concat([lf.weights[ds][f].astype(float) / (lf.weights[ds][f].astype(float).std(ddof=1) or 1.0)
                         for ds in active[f] if ds in lf.weights])
        std.index = std.index.astype(str)
        score = F[f].to_numpy(float)
        r_all = (st.row_correlation(E, score) if len(samples) >= 3
                 else np.full(len(eigengenes), np.nan))
        r_of = pd.Series(r_all, index=eigengenes.index.astype(str))
        for g, feats in members.items():
            w = std.reindex(feats).dropna()
            if len(w) < min_size:
                continue
            dts = {i.split("_", 1)[0] for i in w.index}
            out.append([f, g, JOINT if len(dts) > 1 else next(iter(dts)), len(w), float(r_of.get(str(g), np.nan)),
                        float(w.mean())])
    return pd.DataFrame(out, columns=cols)
