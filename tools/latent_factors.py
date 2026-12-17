"""Shared latent factors across data types (MOFA+; Argelaguet et al. 2020, Genome Biology 21:111).

A label-free pipeline stage: MOFA+ is fitted to the log-scale values of the features selected for
grouping, one view per data type, with non-detected values left missing. Each factor is described by
the variance it explains in every data type ("shared" when it explains at least ``shared_min_r2`` in
two or more) and by its stability over restarts. What the factors mean (design associations and the
share of variance the design explains) is computed later by the explorer bundle, which knows the design.
"""
from __future__ import annotations

import contextlib
import io
import json
import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import tools.preprocessing as prep

log = logging.getLogger(__name__)

OUTPUT_DIR = "latent_factors"
DEFAULTS = {
    "enabled": True,
    "n_factors": 15,               # starting number; MOFA+ prunes unused factors
    "max_features_per_view": 5000,
    "drop_r2": 0.01,               # drop a factor explaining less than this fraction in every data type
    "shared_min_r2": 0.02,         # shared: explains at least this fraction in two or more data types
    "n_restarts": 5,
    "convergence": "medium",       # fast | medium | slow (mofapy2 convergence_mode)
    "seed": 0,
}
CONVERGENCE_MODES = ("fast", "medium", "slow")
MAX_ITER = 3000
STABLE_MIN = 0.8                   # median best |r| with the factors of the other restarts


def settings(cfg: Optional[dict]) -> dict:
    """Validated ``analysis.latent_factors`` settings (defaults for keys that are left out)."""
    cfg = dict(cfg or {})
    unknown = sorted(set(cfg) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown analysis.latent_factors keys: {unknown}; expected {sorted(DEFAULTS)}")
    out = {**DEFAULTS, **{k: v for k, v in cfg.items() if v is not None}}
    if out["convergence"] not in CONVERGENCE_MODES:
        raise ValueError(f"analysis.latent_factors.convergence must be one of {list(CONVERGENCE_MODES)}")
    for key in ("n_factors", "max_features_per_view", "n_restarts"):
        if int(out[key]) < 1:
            raise ValueError(f"analysis.latent_factors.{key} must be at least 1")
        out[key] = int(out[key])
    for key in ("drop_r2", "shared_min_r2"):
        out[key] = float(out[key])
        if not 0 <= out[key] < 1:
            raise ValueError(f"analysis.latent_factors.{key} must be a fraction in [0, 1)")
    out["enabled"] = bool(out["enabled"])
    out["seed"] = int(out["seed"])
    return out


def select_view_features(data: pd.DataFrame, max_features: int) -> pd.Index:
    """The ``max_features`` most variable features (mean-adjusted variance; label-free)."""
    data = data.loc[data.notna().sum(axis=1) >= 3]
    data = data.loc[data.var(axis=1, ddof=1).fillna(0) > 0]
    if len(data) <= max_features:
        return data.index
    score = prep.variance_score(data)
    return score.sort_values(ascending=False).index[:max_features]


@dataclass
class LatentFactors:
    factors: pd.DataFrame              # samples x factors (LF1, LF2, ...)
    weights: Dict[str, pd.DataFrame]   # data type -> features x factors
    r2: pd.DataFrame                   # factors x data types (fraction of variance explained)
    r2_total: pd.Series                # data type -> fraction explained by all factors together
    factor_class: pd.Series            # factor -> "shared" | "<dtype>-specific"
    stability: pd.Series               # factor -> median best |r| with the other restarts' factors
    elbo: List[float]                  # final ELBO per restart
    best_restart: int
    model: object = None               # mofapy2 entry point of the best restart (for saving)


def _centered(Y: pd.DataFrame) -> np.ndarray:
    """samples x features, centred on the observed values (NaN kept)."""
    X = Y.T.to_numpy(float)
    return X - np.nanmean(X, axis=0, keepdims=True)


def variance_explained(views: Dict[str, pd.DataFrame], Z: np.ndarray, W: Dict[str, np.ndarray]):
    """R2 per factor and data type, and in total, over the observed values of each view
    (the definition MOFA+ uses)."""
    per, total = {}, {}
    for v, Y in views.items():
        X = _centered(Y)
        obs = np.isfinite(X)
        Xo = np.where(obs, X, 0.0)
        ss = float((Xo ** 2).sum())
        per[v] = [1 - float((np.where(obs, X - np.outer(Z[:, k], W[v][:, k]), 0.0) ** 2).sum()) / ss
                  for k in range(Z.shape[1])]
        total[v] = 1 - float((np.where(obs, X - Z @ W[v].T, 0.0) ** 2).sum()) / ss
    return per, total


def classify(r2: pd.DataFrame, shared_min_r2: float) -> pd.Series:
    """``shared`` when a factor explains at least ``shared_min_r2`` in two or more data types,
    otherwise specific to the data type where it explains most."""
    out = {}
    for f, row in r2.iterrows():
        out[f] = "shared" if int((row >= shared_min_r2).sum()) >= 2 else f"{row.idxmax()}-specific"
    return pd.Series(out, name="factor_class")


def _fit_once(views: Dict[str, pd.DataFrame], samples: List[str], s: dict, seed: int):
    from mofapy2.run.entry_point import entry_point
    names = list(views)
    data = [[views[v].reindex(columns=samples).T.to_numpy(float)] for v in names]
    buf = io.StringIO()
    # mofapy2 evaluates S*log(S) at S = 0 or 1 in the spike-and-slab bound (harmless 0*log 0 warnings)
    with contextlib.redirect_stdout(buf), np.errstate(divide="ignore", invalid="ignore"):
        ent = entry_point()
        ent.set_data_options(scale_views=False, scale_groups=False, center_groups=True)
        ent.set_data_matrix(data, views_names=names, groups_names=["all"], samples_names=[samples],
                            features_names=[list(views[v].index.astype(str)) for v in names])
        ent.set_model_options(factors=s["n_factors"], spikeslab_weights=True, ard_weights=True)
        ent.set_train_options(iter=MAX_ITER, convergence_mode=s["convergence"], dropR2=s["drop_r2"] or None,
                              seed=seed, verbose=False, quiet=True, gpu_mode=False)
        ent.build()
        ent.run()
    nodes = ent.model.getNodes()
    Z = np.asarray(nodes["Z"].getExpectation(), float)
    W = {v: np.asarray(w, float) for v, w in zip(names, nodes["W"].getExpectation())}
    elbo = np.asarray(ent.model.getTrainingStats().get("elbo", []), float)
    elbo = elbo[np.isfinite(elbo)]
    return ent, Z, W, (float(elbo[-1]) if len(elbo) else -np.inf)


def _best_abs_corr(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """For each column of A, the largest |r| with any column of B."""
    if A.shape[1] == 0 or B.shape[1] == 0:
        return np.zeros(A.shape[1])
    a = (A - A.mean(0)) / np.maximum(A.std(0), 1e-12)
    b = (B - B.mean(0)) / np.maximum(B.std(0), 1e-12)
    return np.abs(a.T @ b / len(A)).max(axis=1)


def fit_latent_factors(views: Dict[str, pd.DataFrame], s: dict) -> LatentFactors:
    """Fit MOFA+ ``n_restarts`` times and keep the restart with the highest ELBO.

    ``views``: data type -> features x samples log-scale values, NaN where not observed. Samples
    missing from a view are allowed (missing view)."""
    samples = sorted(set().union(*[set(v.columns.astype(str)) for v in views.values()]))
    views = {k: v.set_axis(v.columns.astype(str), axis=1).reindex(columns=samples) for k, v in views.items()}
    fits = [_fit_once(views, samples, s, s["seed"] + i) for i in range(s["n_restarts"])]
    elbos = [f[3] for f in fits]
    best = int(np.argmax(elbos))
    ent, Z, W, _ = fits[best]

    per, total = variance_explained(views, Z, W)
    order = np.argsort(-np.sum([per[v] for v in views], axis=0), kind="stable")
    Z = Z[:, order]
    W = {v: w[:, order] for v, w in W.items()}
    # sign is arbitrary in a factor model: make the largest-|weight| feature load positively
    for k in range(Z.shape[1]):
        allw = np.concatenate([W[v][:, k] for v in views])
        if allw.size and allw[np.argmax(np.abs(allw))] < 0:
            Z[:, k] *= -1
            for v in views:
                W[v][:, k] *= -1
    names = [f"LF{k + 1}" for k in range(Z.shape[1])]
    r2 = pd.DataFrame({v: np.asarray(per[v])[order] for v in views}, index=names)
    others = [f[1] for i, f in enumerate(fits) if i != best]
    stab = (np.median([_best_abs_corr(Z, O) for O in others], axis=0) if others
            else np.full(len(names), np.nan))
    return LatentFactors(
        factors=pd.DataFrame(Z, index=samples, columns=names),
        weights={v: pd.DataFrame(W[v], index=views[v].index.astype(str), columns=names) for v in views},
        r2=r2, r2_total=pd.Series(total), factor_class=classify(r2, s["shared_min_r2"]),
        stability=pd.Series(stab, index=names, name="stability"), elbo=elbos, best_restart=best, model=ent)


def _read(path: str, prefix: str = "") -> pd.DataFrame:
    """CSV matrix with string labels; ``prefix`` (e.g. ``tx``) is added to feature IDs that lack it."""
    df = pd.read_csv(path, index_col=0)
    df.index = [i if not prefix or i.startswith(f"{prefix}_") else f"{prefix}_{i}" for i in df.index.astype(str)]
    df.columns = df.columns.astype(str)
    return df


def build_views(analysis_dir: str, dataset_dirs: Dict[str, str], max_features: int) -> Dict[str, pd.DataFrame]:
    """Selected features of each data type on the log scale (``outlier_filtered_data``), with
    non-detected values set to NaN, capped at ``max_features`` per data type."""
    selected = set(_read(os.path.join(analysis_dir, "integrated_data_selected.csv")).index)
    views = {}
    for ds, d in dataset_dirs.items():
        data = _read(os.path.join(d, "outlier_filtered_data.csv"), ds)
        data = data.loc[data.index.isin(selected)]
        mask_path = os.path.join(d, "detected_mask.csv")
        if os.path.exists(mask_path):
            det = _read(mask_path, ds).reindex(index=data.index, columns=data.columns)
            data = data.where(det.fillna(1).astype(bool))
        keep = select_view_features(data, max_features)
        if len(keep):
            views[ds] = data.loc[keep]
        log.info(f"[latent factors] {ds}: {len(keep)} of {len(data)} selected features")
    return views


def output_files(out_dir: str, dataset_names: List[str]) -> List[str]:
    return [os.path.join(out_dir, n) for n in
            ["factors.csv", "variance_explained.csv", "training.json"] + [f"weights_{d}.csv" for d in dataset_names]]


def run_stage(analysis_dir: str, dataset_dirs: Dict[str, str], pairing: str, cfg: Optional[dict],
              overwrite: bool = False) -> dict:
    """Fit and write ``<analysis_dir>/latent_factors/``; returns the training summary."""
    s = settings(cfg)
    out_dir = os.path.join(analysis_dir, OUTPUT_DIR)
    info_path = os.path.join(out_dir, "training.json")
    if not overwrite and os.path.exists(info_path):
        with open(info_path) as fh:
            info = json.load(fh)
        if info.get("settings") == s and info.get("pairing") == pairing:
            log.info(f"[latent factors] up to date: {out_dir}")
            return info
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        os.remove(os.path.join(out_dir, f))
    info: dict = {"settings": s, "pairing": pairing, "method": "MOFA+ (mofapy2)"}
    if not s["enabled"]:
        info["skipped"] = "disabled (analysis.latent_factors.enabled: false)"
    elif pairing != "paired":
        info["skipped"] = "requires paired samples (analysis.replicate_pairing: paired)"
    else:
        views = build_views(analysis_dir, dataset_dirs, s["max_features_per_view"])
        if len(views) < 2:
            info["skipped"] = "needs at least two data types with selected features"
    if "skipped" in info:
        log.info(f"[latent factors] skipped: {info['skipped']}")
    else:
        res = fit_latent_factors(views, s)
        res.factors.rename_axis("sample_id").to_csv(os.path.join(out_dir, "factors.csv"))
        for v, w in res.weights.items():
            w.rename_axis("feature_id").to_csv(os.path.join(out_dir, f"weights_{v}.csv"))
        ve = res.r2.copy()
        ve["factor_class"] = res.factor_class
        ve["stability"] = res.stability
        ve.rename_axis("factor").to_csv(os.path.join(out_dir, "variance_explained.csv"))
        with contextlib.redirect_stdout(io.StringIO()):
            res.model.save(os.path.join(out_dir, "model.hdf5"), save_data=False)
        info.update({
            "n_factors": int(res.factors.shape[1]),
            "n_samples": int(res.factors.shape[0]),
            "features_per_view": {v: int(w.shape[0]) for v, w in res.weights.items()},
            "r2_total": {v: round(float(x), 4) for v, x in res.r2_total.items()},
            "elbo": [round(e, 2) for e in res.elbo],
            "best_restart": res.best_restart,
            "stable_min": STABLE_MIN,
            "n_shared": int((res.factor_class == "shared").sum()),
        })
        log.info(f"[latent factors] {info['n_factors']} factors ({info['n_shared']} shared); "
                 f"variance explained {info['r2_total']}")
    with open(info_path, "w") as fh:
        json.dump(info, fh, indent=1)
    return info
