"""Build the explorer bundle: everything the Dash explorer needs, precomputed.

The bundle (``<analysis_dir>/explorer/``) is self-contained: copy the folder anywhere and
open it with ``jgi-integrate explore --bundle <folder>``.

The explorer answers five questions; the statistics behind each (the explorer's Methods page
describes them in full):

1. Design effects (``user_settings.design``, see ``tools.design``): one linear model per data
   type on the per-sample log2 data of every integrated feature (``outlier_filtered_data``: the
   features that passed the presence/magnitude and replicate-outlier filters, none of which depends
   on the group means tested). Repeated measures of one unit (``design.block``)
   are modelled with a consensus within-block correlation and generalized least squares.
   Variances are moderated with an abundance-dependent prior (limma-trend); raw RNA-seq counts
   get voom precision weights instead. Comparisons are estimated-marginal-mean contrasts:
   moderated t (one df) or F (several df), BH within each comparison and data type.
   Processes: one set test per set and 1-df comparison - ``fry`` (self-contained, directional)
   for data-driven groups, ``camera`` (competitive) for terms - with one scope per set (jointly
   across data types for a set spanning them in a paired run, camera on each data type's
   statistics centred and scaled first; otherwise per data type). BH within each comparison and
   annotation type (or the groups). Each comparison's effect is a level minus its reference
   (``tools.design``); the manifest records what it means and, for comparisons between
   repeated-measures units, the units on each side.
2. Data-driven sets: the run's groups (and the MOFA+ factors of the ``latent_factors`` stage,
   tested against the design, interpreted with camera of terms on their weights and related to
   the groups descriptively, ``tools.explorer_bundle.factors``).
3. Knowledge-driven sets: the annotation long table, with the number of data types per term.
4. Bait -> co-varying features: computed live in the explorer from ``abundance_z``
   (``explorer.bait``); nothing is tested.
5. Knowledge vs data, descriptive (``tools.explorer_bundle.covariation``): per term, its coherence (mean
   correlation between members) beside random sets of features of the same data types and annotation
   type, and how its grouped features spread over the data-driven groups beside random sets. The
   groups are never named after terms. Terms over-represented in a group are listed on that group's
   page: data-type-stratified exact hypergeometric test, BH per annotation type over every term x group
   pair that could share a feature (``tools.explorer_bundle.enrichment``).

Counting units: features that measure one compound (same compound key) count once, through a
representative feature, in every test that counts features (enrichment, set tests).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tools import annotation_types as annot
from tools import design as dz
from tools import metadata as md
from tools import preprocessing as prep
from tools.explorer_bundle import context as cx
from tools.explorer_bundle import covariation as cov
from tools.explorer_bundle import embed, redundancy, structure
from tools.explorer_bundle import enrichment as enr
from tools.explorer_bundle import factors as fac
from tools.explorer_bundle import network as net
from tools.explorer_bundle import settests as stt
from tools.explorer_bundle import stats as st
from tools.explorer_bundle.load import ANALYSIS_SOURCES, DATASET_SOURCES, DatasetData, RunData, load_run, read_json

log = logging.getLogger(__name__)

SCHEMA_VERSION = 9
BUNDLE_DIRNAME = "explorer"
P_VALUE_COLUMNS = {"p", "padj", "best_padj"}
JOINT = "joint"

DEFAULT_CONFIG = {
    "min_set_size": 3,            # terms/groups need this many features (in their scope) for set tests
    "fdr": 0.05,
    "network_k": 5,               # neighbours per feature in the derived network (non-network methods)
    "adduct_rt_tol": 0.1,         # minutes; co-elution window for adduct/isotope flags
    "adduct_ppm": 10.0,           # m/z tolerance for adduct/isotope flags
    "adduct_min_r": 0.9,          # minimum correlation for adduct/isotope flags
    "condition_specific_rate": 0.8,  # detected in >= this share of one condition and absent in another
    "genomic_window": 10,         # genes either side: genome neighbours (tx/px context) and the locus view
    "seed": 0,
}

ASSOC_SCHEMA = pa.schema([
    ("entity_type", pa.string()), ("entity_id", pa.string()), ("variable", pa.string()),
    ("contrast", pa.string()), ("test", pa.string()), ("statistic", pa.float32()), ("effect", pa.float32()),
    ("p", pa.float64()), ("padj", pa.float64()), ("n", pa.int32()), ("unit", pa.string()), ("dtype", pa.string()),
])

FEATURE_TESTS = {"t": "moderated t", "F": "moderated F"}
SET_TEST = {"group": "fry", "term": "camera"}   # one set test per kind of set


def bundle_dir_for(analysis_dir: str) -> str:
    return os.path.join(analysis_dir, BUNDLE_DIRNAME)


def design_hash(design_config: Optional[dict]) -> str:
    text = json.dumps(design_config or {}, sort_keys=True, default=str)
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def bundle_is_current(analysis_dir: str, design_config: Optional[dict] = None) -> bool:
    """True when the bundle has the current schema, was built with this design and no source
    file changed since."""
    manifest = read_json(os.path.join(bundle_dir_for(analysis_dir), "manifest.json"))
    if not manifest or manifest.get("schema_version") != SCHEMA_VERSION:
        return False
    if manifest.get("design_hash") != design_hash(design_config):
        return False
    proc_dir = os.path.dirname(os.path.abspath(analysis_dir))
    recorded = manifest.get("sources", {})
    analysis_name = os.path.basename(os.path.abspath(analysis_dir))
    # a source that appeared since the build (e.g. a context file added to a dataset) makes it stale
    dataset_dirs = {os.path.dirname(rel) for rel in recorded
                    if not (rel + os.sep).startswith(analysis_name + os.sep)}
    expected = [os.path.join(analysis_name, n) for n in ANALYSIS_SOURCES] + \
               [os.path.join(d, n) for d in sorted(dataset_dirs) for n in DATASET_SOURCES]
    for rel in expected:
        if os.path.exists(os.path.join(proc_dir, rel)) and rel not in recorded:
            return False
    for rel, mtime in recorded.items():
        path = os.path.join(proc_dir, rel)
        if not os.path.exists(path) or os.path.getmtime(path) > mtime + 1e-6:
            return False
    return True


def _write(df: pd.DataFrame, out_dir: str, name: str, index: bool = False) -> None:
    df = df.copy()
    for c in df.columns:
        # p-values keep float64: float32 underflows to 0 below ~1e-45, common for strong effects
        if df[c].dtype == "float64" and c not in P_VALUE_COLUMNS:
            df[c] = df[c].astype("float32")
        elif df[c].dtype == object:
            df[c] = df[c].astype(str).where(df[c].notna(), None)
    df.columns = [str(c) for c in df.columns]
    df.to_parquet(os.path.join(out_dir, f"{name}.parquet"), index=index)


class _AssocWriter:
    """Streams association tables to one parquet file, one row group per chunk, sorted so that
    DuckDB can skip row groups when the app asks for one (entity type, variable, comparison)."""

    def __init__(self, path: str):
        self.path = path
        self.writer = pq.ParquetWriter(path, ASSOC_SCHEMA)
        self.rows = 0
        self.tests: Dict[str, int] = {}

    def write(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        df = df.sort_values(["entity_type", "variable", "contrast", "p"], kind="stable")
        for t, n in df["test"].value_counts().items():
            self.tests[t] = self.tests.get(t, 0) + int(n)
        self.rows += len(df)
        self.writer.write_table(pa.Table.from_pandas(df[ASSOC_SCHEMA.names], schema=ASSOC_SCHEMA,
                                                     preserve_index=False), row_group_size=100_000)

    def close(self) -> None:
        self.writer.close()


def _display_names(ann: pd.DataFrame, dataset_names: List[str],
                   gene_coords: Optional[pd.DataFrame] = None) -> pd.Series:
    """Each feature's name: the first of its dataset's ``annot.NAME_COLUMNS``; tx/px genes the
    annotation tables leave unnamed fall back to their GFF ``product``."""
    out = pd.Series("", index=ann["feature_id"].to_numpy(), dtype=object)
    frame = ann.set_index("feature_id")
    for ds in dataset_names:
        is_ds = frame.index.str.startswith(f"{ds}_")
        names = annot.first_names(frame.loc[is_ds], annot.name_columns(frame.columns, f"{ds}_"))
        out.loc[names.index] = names.to_numpy()
    if gene_coords is not None and not gene_coords.empty:
        product = gene_coords["product"].reindex(out.index)
        fill = (out == "") & product.notna()
        out[fill] = product[fill].astype(str).str[:120]
    return out


def _group_scores(z: pd.DataFrame, groups: pd.Series):
    """Eigengenes (display), variance explained, coherence and per-feature membership (kME)."""
    eig, info, kme = {}, {}, pd.Series(np.nan, index=groups.index, dtype=float)
    for g, members in groups.groupby(groups).groups.items():
        if md.is_noise_label(g):
            continue
        members = [m for m in members if m in z.index]
        if not members:
            continue
        Z = z.loc[members].to_numpy(dtype=float)
        e, ve = st.eigengene(Z)
        eig[g] = e
        kme.loc[members] = st.row_correlation(Z, e)
        coherence = float(cov.mean_correlation(cov.unit_rows(Z)[None])[0])
        info[g] = {"eigengene_var_explained": ve, "coherence": coherence}
    E = pd.DataFrame(eig, index=z.columns).T
    return E, pd.DataFrame(info).T, kme


def _term_eigengenes(z_all: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Eigengene of each tested term's features (rows ``ann_type::term_id``), for display."""
    if pairs.empty:
        return pd.DataFrame(columns=z_all.columns)
    Z = np.nan_to_num(z_all.to_numpy(dtype=float))
    row_of = pd.Series(np.arange(len(z_all)), index=z_all.index)
    sub = pairs[pairs["feature_id"].isin(z_all.index)]
    key = sub["entity_id"].to_numpy()
    rows = row_of.reindex(sub["feature_id"]).to_numpy()
    order = np.argsort(key, kind="stable")
    key, rows = key[order], rows[order]
    bounds = np.flatnonzero(np.r_[True, key[1:] != key[:-1], True])
    names, scores = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        names.append(key[a])
        scores.append(st.eigengene(Z[rows[a:b]])[0])
    if not names:
        return pd.DataFrame(columns=z_all.columns)
    return pd.DataFrame(np.vstack(scores), index=names, columns=z_all.columns)


def _bh_by(df: pd.DataFrame, keys) -> pd.Series:
    return df.groupby(keys, sort=False)["p"].transform(lambda p: st.bh_adjust(p.to_numpy()))


# ---- design-aware model per data type -----------------------------------------------------

@dataclass
class DatasetModel:
    name: str
    design: dz.ModelDesign
    fit: st.LinearFit
    features: pd.Index           # rows of ``Y``
    Y: np.ndarray                # log2 values (voom log2-CPM for counts)
    weights: Optional[np.ndarray]
    method: str                  # "limma-trend" | "voom"
    rho: float                   # consensus within-block correlation (0 without block)

    @property
    def trend(self) -> bool:
        return self.method == "limma-trend"

    @property
    def unit(self) -> str:
        return self.design.block_label() or "sample"

    def complete_rows(self) -> np.ndarray:
        ok = np.isfinite(self.Y).all(axis=1)
        if self.weights is not None:
            ok &= (self.weights > 0).all(axis=1)
        return np.flatnonzero(ok)


def fit_dataset(data: DatasetData, spec: dz.DesignSpec, sample_meta: pd.DataFrame) -> DatasetModel:
    """Fit the design to one data type's samples (voom + duplicateCorrelation for raw counts,
    duplicateCorrelation + limma-trend for log-scale data)."""
    present = set(data.log_data.columns)
    # one sample order for every data type, so paired data types share one design matrix
    design = dz.build_model(spec, sample_meta, [c for c in sample_meta.index.astype(str) if c in present])
    ids = design.sample_ids
    X, block = design.X, design.block_ids
    rho = 0.0
    if data.use_voom:
        counts = data.counts[ids].to_numpy(float)
        lib = data.lib_size.reindex(ids).to_numpy(float)
        Y, w = st.voom(counts, lib, X)
        if block is not None:  # voom and the block correlation depend on each other: iterate once
            rho, _ = st.duplicate_correlation(Y, X, block, weights=w)
            Y, w = st.voom(counts, lib, X, block=block, correlation=rho)
            rho, _ = st.duplicate_correlation(Y, X, block, weights=w)
        fit = st.ebayes(st.lm_fit(Y, X, weights=w, block=block, correlation=rho), trend=False)
        method = "voom"
    else:
        Y = data.log_data[ids].to_numpy(float)
        w = None
        if block is not None:
            rho, _ = st.duplicate_correlation(Y, X, block)
        fit = st.ebayes(st.lm_fit(Y, X, block=block, correlation=rho), trend=True)
        method = "limma-trend"
    log.info(f"[explorer] {data.name}: {method}, {Y.shape[0]} features x {len(ids)} samples, {design.spec.formula()}"
             + (f", block correlation {rho:.3f}" if block is not None else "")
             + f", prior df {fit.df_prior:.1f}")
    return DatasetModel(data.name, design, fit, data.log_data.index, Y, w, method, rho)


def _comparison_keys(models: Dict[str, DatasetModel]) -> List[Tuple[str, str]]:
    keys: List[Tuple[str, str]] = []
    for m in models.values():
        for c in m.design.comparisons:
            if (c.variable, c.label) not in keys:
                keys.append((c.variable, c.label))
    return keys


def _comparison(m: DatasetModel, key: Tuple[str, str]) -> Optional[dz.Comparison]:
    return next((c for c in m.design.comparisons if (c.variable, c.label) == key), None)


def between_unit_replication(m: DatasetModel, c: dz.Comparison) -> Optional[dict]:
    """``{"block", "n_units", "units"}`` when the comparison involves an effect that is constant
    within each repeated-measures unit (e.g. treatment, when the unit is a culture): it is then
    replicated by units, not samples. ``units`` counts the units on each side of a two-level
    comparison. ``None`` for within-unit comparisons and designs without a block."""
    d = m.design
    if d.block_ids is None:
        return None
    between = st.between_columns(d.X, d.block_ids)
    involved = np.any(np.abs(np.atleast_2d(c.L)) > 1e-12, axis=0)
    if not (involved & between).any():
        return None
    out = {"block": d.block_label(), "n_units": int(len(set(d.block_ids))), "units": None}
    if c.sides is not None and d.meta is not None:
        blocks = pd.Series(d.block_ids, index=d.meta.index)
        counts = []
        for cond in c.sides:
            rows = np.logical_and.reduce([d.meta[f].to_numpy() == str(v) for f, v in cond.items()])
            counts.append(int(blocks[rows].nunique()))
        out["units"] = counts
    return out


def feature_tests(models: Dict[str, DatasetModel], writer: _AssocWriter) -> Dict[Tuple[str, str, str], np.ndarray]:
    """Moderated t/F per feature and comparison; BH within each comparison and data type (the FDR of each
    data type's list does not depend on how many features of another data type respond).
    Returns the per-feature effects of 1-df comparisons, ``{(dataset, variable, label): effects}``."""
    effects = {}
    for key in _comparison_keys(models):
        parts = []
        for ds, m in models.items():
            c = _comparison(m, key)
            if c is None:
                continue
            eff, stat, p = st.contrast_test(m.fit, c.L)
            if c.kind == "t":
                effects[(ds, *key)] = eff
            parts.append(pd.DataFrame({
                "entity_type": "feature", "entity_id": m.features, "variable": key[0], "contrast": key[1],
                "test": FEATURE_TESTS[c.kind], "statistic": stat, "effect": eff, "p": p,
                "n": m.fit.n_obs.astype(int), "unit": m.unit, "dtype": ds}))
        tab = pd.concat(parts, ignore_index=True)
        tab = tab[tab["p"].notna()]
        tab["padj"] = _bh_by(tab, ["dtype"])
        writer.write(tab)
    return effects


# ---- set tests ----------------------------------------------------------------------------------

def _rows_by_set(pairs: pd.DataFrame, row_of: pd.Series, min_size: int) -> Dict[str, np.ndarray]:
    """``{entity_id: row indices}`` for sets with at least ``min_size`` rows in ``row_of``."""
    r = row_of.reindex(pairs["feature_id"]).to_numpy(dtype=float)
    ok = np.isfinite(r)
    ids, r = pairs["entity_id"].to_numpy()[ok], r[ok].astype(int)
    if len(r) == 0:
        return {}
    order = np.argsort(ids, kind="stable")
    ids, r = ids[order], r[order]
    bounds = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1], True])
    return {ids[a]: np.unique(r[a:b]) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= min_size}


def _set_rows(results: Dict[str, stt.SetResult], kind: str, mean_effect: Dict[str, float],
              key: Tuple[str, str], unit: str, dtype: str) -> List[dict]:
    return [{"entity_type": kind, "entity_id": eid, "variable": key[0], "contrast": key[1], "test": SET_TEST[kind],
             "statistic": r.statistic, "effect": mean_effect.get(eid, np.nan), "p": r.p, "n": r.n, "unit": unit,
             "dtype": dtype} for eid, r in results.items()]


def _mean_effects(sets: Dict[str, np.ndarray], eff: np.ndarray) -> Dict[str, float]:
    return {k: float(np.nanmean(eff[v])) for k, v in sets.items()}


def set_tests(models: Dict[str, DatasetModel], set_pairs: Dict[str, pd.DataFrame], feature_effects,
              min_size: int, joint: bool, writer: _AssocWriter) -> dict:
    """One test per set and 1-df comparison: fry (self-contained, directional) for data-driven groups,
    camera (competitive) for terms. One scope per set: a set spanning data types is tested jointly
    across them when ``joint`` (paired run, same samples) and every data type has the comparison
    (camera then standardizes each data type's statistics, so a set is compared with the features of
    its own data types);
    every other set in each data type where it has ``min_size`` members. ``set_pairs``:
    ``{"group"|"term": DataFrame(entity_id, feature_id)}`` restricted to counting units. BH within each
    comparison and annotation type (or the groups), across scopes. Returns a summary for the manifest."""
    complete = {ds: m.complete_rows() for ds, m in models.items()}
    for ds, m in models.items():
        n_drop = len(m.features) - len(complete[ds])
        if n_drop:
            log.info(f"[explorer] {ds}: {n_drop} features with missing values are left out of the set tests.")
    row_of = {ds: pd.Series(np.arange(len(rows)), index=models[ds].features[rows]) for ds, rows in complete.items()}
    sets = {ds: {kind: _rows_by_set(pairs, row_of[ds], min_size) for kind, pairs in set_pairs.items()}
            for ds in models}
    joint_sets: Dict[str, Dict[str, np.ndarray]] = {}
    rho_joint = 0.0
    if joint:
        joint_index = [row_of[ds].index for ds in models]
        start = sum(len(row_of[ds]) for ds in models)
        joint_row = pd.Series(np.arange(start), index=pd.Index(np.concatenate([np.asarray(i) for i in joint_index])))
        dts = pd.Series(enr.dtype_of(joint_row.index))
        for kind, pairs in set_pairs.items():
            s = _rows_by_set(pairs, joint_row, min_size)
            joint_sets[kind] = {k: v for k, v in s.items() if dts.iloc[v].nunique() > 1}  # spans data types
        rhos = [m.rho for m in models.values()]
        sizes = [len(complete[ds]) for ds in models]
        if any(r != 0 for r in rhos):
            rho_joint = float(np.tanh(np.average(np.arctanh(np.clip(rhos, -0.99, 0.99)), weights=sizes)))

    def effects_for(m: DatasetModel, rows: np.ndarray, c: dz.Comparison, rho: float):
        w = m.weights[rows] if m.weights is not None else None
        eff = stt.lm_effects(m.Y[rows], m.design.X, c.L[0], weights=w, block=m.design.block_ids, correlation=rho)
        cov = m.fit.amean[rows] if m.trend else None
        return eff, cov

    def run(kind: str, eff: np.ndarray, cov, s: Dict[str, np.ndarray]) -> Dict[str, stt.SetResult]:
        if kind == "group":
            return stt.fry(stt.standardize_effects(eff, cov), s)
        return stt.camera(stt.camera_stat(eff, cov), s)

    n_tested = {"group": 0, "term": 0}
    n_joint = {"group": 0, "term": 0}
    for key in _comparison_keys(models):
        usable = {ds: c for ds, c in ((ds, _comparison(m, key)) for ds, m in models.items())
                  if c is not None and c.kind == "t" and len(complete[ds]) >= 3}
        if not usable:
            continue
        joint_here = joint and len(usable) == len(models)
        skip = {kind: set(joint_sets.get(kind, {})) if joint_here else set() for kind in set_pairs}
        out: List[dict] = []
        joint_parts = []
        for ds, c in usable.items():
            m = models[ds]
            rows = complete[ds]
            eff, cov = effects_for(m, rows, c, m.rho)
            feat_eff = feature_effects[(ds, *key)][rows]
            for kind in ("group", "term"):
                s = {k: v for k, v in sets[ds].get(kind, {}).items() if k not in skip[kind]}
                if s:
                    out += _set_rows(run(kind, eff, cov, s), kind, _mean_effects(s, feat_eff), key, m.unit, ds)
            if joint_here:
                if m.rho != rho_joint:
                    eff, cov = effects_for(m, rows, c, rho_joint)
                joint_parts.append((eff, cov, feat_eff))
        if joint_here:
            feat_eff = np.concatenate([p[2] for p in joint_parts])
            unit = next(iter(models.values())).unit
            for kind in ("group", "term"):
                s = joint_sets.get(kind) or {}
                if not s:
                    continue
                if kind == "group":
                    res = stt.fry(np.vstack([stt.standardize_effects(e, cv) for e, cv, _ in joint_parts]), s)
                else:
                    res = stt.camera(np.concatenate([stt.standardize_by_type(stt.camera_stat(e, cv))
                                                     for e, cv, _ in joint_parts]), s)
                out += _set_rows(res, kind, _mean_effects(s, feat_eff), key, unit, JOINT)
                n_joint[kind] = max(n_joint[kind], len(s))
        if not out:
            continue
        tab = pd.DataFrame(out)
        tab = tab[tab["p"].notna()]
        family = np.where(tab["entity_type"] == "term", tab["entity_id"].str.split("::").str[0], "group")
        tab["padj"] = _bh_by(tab.assign(_family=family), ["_family"])
        for kind in n_tested:
            n_tested[kind] = max(n_tested[kind], int(tab.loc[tab["entity_type"] == kind, "entity_id"].nunique()))
        writer.write(tab)
    return {"joint": bool(joint), "joint_block_correlation": rho_joint if joint else None, "tests": SET_TEST,
            "n_groups_tested": n_tested["group"], "n_terms_tested": n_tested["term"],
            "n_groups_joint": n_joint["group"], "n_terms_joint": n_joint["term"]}


def _joint_possible(models: Dict[str, DatasetModel], pairing: str) -> Tuple[bool, str]:
    if pairing != "paired":
        return False, "unpaired run: samples of different data types are not matched"
    if len(models) < 2:
        return False, "only one data type has a model"
    first = next(iter(models.values())).design
    for m in models.values():
        if m.design.sample_ids != first.sample_ids or m.design.X.shape != first.X.shape \
                or not np.allclose(m.design.X, first.X):
            return False, "data types were measured on different sets of samples"
    return True, ""


# ---- units, sets, detection ------------------------------------------------------------------------

def counting_units(run: RunData, feature_ids, mean_abundance: pd.Series) -> pd.DataFrame:
    """``feature_id, compound_key, representative, duplicate_of`` for ``feature_ids``."""
    return redundancy.units_from_annotation_table(run.annotations, feature_ids, run.dataset_names, mean_abundance)


def usable_terms(long_ann: pd.DataFrame, units: set, settings: dict) -> pd.DataFrame:
    """Feature-term rows of ``long_ann`` that the set tests use: counting units only, KEGG global maps
    excluded and the largest terms (above ``max_term_fraction`` of the annotated features of the type)
    dropped, as in the enrichment test."""
    sub = long_ann[long_ann["feature_id"].isin(units)].drop_duplicates(["ann_type", "term_id", "feature_id"])
    if settings["exclude_global_maps"]:
        sub = sub[~sub["term_id"].astype(str).str.match(enr.KEGG_GLOBAL_MAP_RE)]
    frac = settings.get("max_term_fraction")
    if frac is not None and len(sub):
        n_ann = sub.groupby("ann_type")["feature_id"].transform("nunique")
        size = sub.groupby(["ann_type", "term_id"])["feature_id"].transform("size")
        sub = sub[size <= frac * n_ann]
    return sub.reset_index(drop=True)


def term_pairs(usable: pd.DataFrame) -> pd.DataFrame:
    """``entity_id, feature_id`` of the set-test terms (rows of ``usable_terms``)."""
    return pd.DataFrame({"entity_id": (usable["ann_type"] + "::" + usable["term_id"].astype(str)).to_numpy(),
                         "feature_id": usable["feature_id"].to_numpy()})


def condition_labels(sample_meta: pd.DataFrame, spec: dz.DesignSpec, types: Dict[str, str]) -> Tuple[str, pd.Series]:
    """Sample -> condition label, for detection rates: the link table's ``group`` column, or the
    combination of the categorical design factors."""
    if "group" in sample_meta.columns and sample_meta["group"].notna().all():
        return "group", sample_meta["group"].astype(str)
    cat = [f for f in spec.factors if types.get(f) == "categorical"]
    if not cat:
        return "", pd.Series("all", index=sample_meta.index)
    return " × ".join(cat), sample_meta[cat].astype(str).agg(" | ".join, axis=1)


def detection_tables(datasets: Dict[str, DatasetData], conditions: pd.Series, specific_rate: float):
    """Per-condition detection rate of features with any non-detected sample (long table) and
    per-feature ``detection_rate`` / ``condition_specific`` (detected in at least
    ``specific_rate`` of one condition's samples and in none of another's; descriptive)."""
    long_parts, per_feature = [], []
    for ds, data in datasets.items():
        if data.detected is None:
            continue
        det = data.detected.reindex(columns=[c for c in data.detected.columns if c in conditions.index])
        if det.empty:
            continue
        overall = det.mean(axis=1)
        partial = det.index[overall < 1]
        rates = det.loc[partial].T.groupby(conditions.reindex(det.columns).to_numpy()).mean().T
        specific = (rates.max(axis=1) >= specific_rate) & (rates.min(axis=1) == 0)
        per_feature.append(pd.DataFrame({"detection_rate": overall,
                                         "condition_specific": specific.reindex(overall.index, fill_value=False).astype(bool)}))
        if len(rates):
            lt = rates.rename_axis("feature_id").reset_index().melt(id_vars="feature_id", var_name="condition",
                                                                     value_name="rate")
            long_parts.append(lt)
    long_df = pd.concat(long_parts, ignore_index=True) if long_parts else \
        pd.DataFrame(columns=["feature_id", "condition", "rate"])
    feat = pd.concat(per_feature) if per_feature else pd.DataFrame(columns=["detection_rate", "condition_specific"])
    return long_df, feat


def mx_input_summary(datasets_config: Optional[dict], dataset_names: List[str]) -> Optional[dict]:
    """``{"method", "name", "quantity"}`` of the metabolomics input (datasets.mx.method); None without mx
    or when the configs are unknown."""
    if datasets_config is None or "mx" not in dataset_names:
        return None
    method = prep.mx_method(datasets_config.get("mx"))
    return {"method": method, "name": prep.MX_METHOD_NAMES[method], "quantity": prep.MX_METHOD_QUANTITY[method]}


def outlier_settings(datasets_config: Optional[dict], dataset_names: List[str]) -> Dict[str, dict]:
    """``{dataset: {"method", "alpha"}}`` of the replicate outlier filter; empty when the configs are unknown."""
    if datasets_config is None:
        return {}
    out = {}
    for ds in dataset_names:
        step = (((datasets_config.get(ds) or {}).get("normalization_parameters") or {}).get("outlier_filter")) or {}
        method = step.get("method") or "none"
        alpha = (step.get("params") or {}).get("alpha", prep.DEFAULT_OUTLIER_ALPHA) if method != "none" else None
        out[ds] = {"method": method, "alpha": None if alpha is None else float(alpha)}
    return out


MS_INFO_COLUMNS = {"mz": "mz", "rt": "rt", "library_score": "library_score", "compound_key": "compound_key",
                   "compound_hit": "compound_hit", "compound_hit_rank": "compound_hit_rank",
                   "predicted_formula": "formula", "formula_source": "formula_source"}


def ms_feature_info(run: RunData) -> pd.DataFrame:
    """m/z, retention time, library score, identifying-hit and predicted-formula columns of the
    annotation table (``MS_INFO_COLUMNS``: annotation-table column -> output column)."""
    ann = run.annotations.set_index("feature_id")
    out = pd.DataFrame(index=ann.index)
    text = ("compound_key", "compound_hit", "formula", "formula_source")
    for src, col in MS_INFO_COLUMNS.items():
        vals = None
        for ds in run.dataset_names:
            c = f"{ds}_{src}"
            if c in ann.columns:
                v = ann[c] if col in text else pd.to_numeric(ann[c], errors="coerce")
                vals = v if vals is None else vals.where(vals.notna() & (vals != ""), v)
        if vals is not None:
            out[col] = vals
    for col in text:
        if col in out:
            k = out[col].astype(str)
            out[col] = k.where(out[col].notna() & ~k.str.lower().isin(list(annot.MISSING_TOKENS)), "")
    return out


# ---- main ---------------------------------------------------------------------------------------------

def build_explorer_bundle(
    analysis_dir: str,
    explorer_config: Optional[dict] = None,
    dataset_names: Optional[List[str]] = None,
    design_config: Optional[dict] = None,
    enrichment_config: Optional[dict] = None,
    datasets_config: Optional[dict] = None,
    run_info: Optional[dict] = None,
    force: bool = False,
) -> str:
    """Compute and write ``<analysis_dir>/explorer/``. Returns the bundle path.

    ``design_config``: ``user_settings.design`` (project.yml); ``enrichment_config``:
    ``analysis.pathway_enrichment`` (term/group filters for every term test)."""
    out = bundle_dir_for(analysis_dir)
    if not force and bundle_is_current(analysis_dir, design_config):
        log.info(f"Explorer bundle is current: {out}")
        return out
    t_start = time.time()
    cfg = {**DEFAULT_CONFIG, **(explorer_config or {})}
    unknown = set(cfg) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"explorer config: unknown keys {sorted(unknown)}; allowed: {sorted(DEFAULT_CONFIG)}")
    enrich_cfg = enr.enrichment_settings(enrichment_config)
    run_info = dict(run_info or {})
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):     # a rebuild keeps no table of an earlier build (removed tables, factors not refitted)
        if f.endswith(".parquet") or f in ("manifest.json", "native_structure.json"):
            os.remove(os.path.join(out, f))
    timings = {}

    def tick(label, t0):
        timings[label] = round(time.time() - t0, 1)
        log.info(f"[explorer] {label}: {timings[label]}s")

    t0 = time.time()
    run = load_run(analysis_dir, dataset_names, datasets_config, run_info.get("replicate_pairing"))
    run_info.setdefault("replicate_pairing", run.pairing)
    groups = run.groups[run.groups.index.isin(run.z_all.index)]
    log_all = pd.concat([d.log_data for d in run.datasets.values()]) if run.datasets else pd.DataFrame()
    mean_abundance = log_all.mean(axis=1) if not log_all.empty else pd.Series(dtype=float)
    tick("load", t0)

    # ---- design and models --------------------------------------------------------------
    t0 = time.time()
    spec = dz.spec_from_config(design_config, run.sample_metadata, run.dataset_names)
    models: Dict[str, DatasetModel] = {}
    design_log = logging.getLogger(dz.__name__)
    level = design_log.level
    try:
        for i, (ds, data) in enumerate(run.datasets.items()):
            if i == 1:  # design warnings (nested factors, dropped columns) are the same for every data type
                design_log.setLevel(logging.ERROR)
            models[ds] = fit_dataset(data, spec, run.sample_metadata)
    finally:
        design_log.setLevel(level)
    if not models:
        raise RuntimeError("No data type has log-scale data (log_data.csv); run the normalize stage first.")
    skipped = sorted({s for m in models.values() for s in m.design.skipped})
    factor_types = next(iter(models.values())).design.types
    first_spec = next(iter(models.values())).design.spec   # after dropping nested/aliased factors
    notes = list(dict.fromkeys(n for m in models.values() for n in m.design.spec.notes))
    model_spec = dataclasses.replace(first_spec, notes=notes)
    tick("models", t0)

    # ---- annotations and counting units -------------------------------------------------
    t0 = time.time()
    ann_types = annot.detect_annotation_types(run.annotations, run.dataset_names, datasets_config)
    all_ids = pd.Index(run.z_all.index.astype(str))   # integrated = tested (load_run checks)
    ann = run.annotations[run.annotations["feature_id"].isin(all_ids)]
    long_ann = annot.explode_all(ann, ann_types)
    term_names = long_ann.drop_duplicates(["ann_type", "term_id"]).set_index(["ann_type", "term_id"])["term_name"]
    units = counting_units(run, all_ids, mean_abundance)
    reps = set(units.loc[units["representative"], "feature_id"])
    duplicates = set(units.loc[~units["representative"], "feature_id"])
    msinfo = ms_feature_info(run)
    adducts = pd.DataFrame(columns=redundancy.ADDUCT_COLUMNS)
    if {"mz", "rt"} <= set(msinfo.columns) and not log_all.empty:
        adducts = redundancy.adduct_flags(msinfo["mz"], msinfo["rt"], log_all, rt_tol=float(cfg["adduct_rt_tol"]),
                                          ppm=float(cfg["adduct_ppm"]), min_r=float(cfg["adduct_min_r"]))
    tick("annotations and counting units", t0)

    # ---- associations -------------------------------------------------------------------
    t0 = time.time()
    joint, joint_reason = _joint_possible(models, run.pairing)
    usable = usable_terms(long_ann, reps, enrich_cfg)   # set tests
    tpairs = term_pairs(usable)
    real_groups = groups[~groups.map(md.is_noise_label)]
    gpairs = pd.DataFrame({"entity_id": real_groups.to_numpy(), "feature_id": real_groups.index})
    gpairs = gpairs[gpairs["feature_id"].isin(reps)]
    writer = _AssocWriter(os.path.join(out, "associations.parquet"))
    try:
        effects = feature_tests(models, writer)
        tick("feature tests", t0)
        t0 = time.time()
        set_summary = set_tests(models, {"group": gpairs, "term": tpairs}, effects, int(cfg["min_set_size"]), joint,
                                writer)
        tick("set tests", t0)
        t0 = time.time()
        E, ginfo, kme = _group_scores(run.z_selected, groups)   # eigengenes: display and factor groups
        lf = run.latent
        lf_tables, lf_summary = {}, {"available": False}
        if lf is not None and lf.skipped:
            lf_summary["skipped"] = lf.skipped
        elif lf is not None:
            f_assoc, f_design, f_info = fac.factor_design_tests(lf, spec, run.sample_metadata)
            writer.write(f_assoc)
            f_sets = fac.factor_set_tests(lf, {"term": tpairs}, int(cfg["min_set_size"]), joint)
            f_groups = fac.factor_group_table(lf, E, gpairs, int(cfg["min_set_size"]))
            lf_tables = {"factors": lf.factors.rename_axis("sample_id").reset_index(),
                         "factor_weights": fac.weights_long(lf), "factor_design": f_design, "factor_sets": f_sets,
                         "factor_groups": f_groups}
            lf_summary = _latent_summary(lf, f_assoc, f_design, f_sets, f_info, float(cfg["fdr"]))
            tick("latent factors", t0)
    finally:
        writer.close()
    if not joint:
        set_summary["joint_reason"] = joint_reason

    # ---- eigengenes (display) and sample embedding --------------------------------------
    t0 = time.time()
    tsizes = tpairs.groupby("entity_id")["feature_id"].transform("size")
    T = _term_eigengenes(run.z_all, tpairs[tsizes >= int(cfg["min_set_size"])])
    sample_coords, explained = embed.sample_embedding(run.z_selected, seed=cfg["seed"])
    tick("eigengenes and sample embedding", t0)

    # ---- knowledge vs data: term coherence and spread (descriptive), enrichment (counting units) -------
    t0 = time.time()
    at_keys = [a.key for a in ann_types]
    unit_groups = groups[groups.index.isin(reps)]
    covariation = cov.term_covariation(run.z_all, tpairs, int(cfg["min_set_size"]), seed=cfg["seed"])
    spread = cov.term_spread(long_ann, unit_groups, at_keys, min_term_size=enrich_cfg["min_term_size"],
                             exclude_global_maps=enrich_cfg["exclude_global_maps"],
                             max_term_fraction=enrich_cfg["max_term_fraction"], seed=cfg["seed"])
    tick("term coherence and spread", t0)
    t0 = time.time()
    enrich, enrich_family = enr.enrichment_table(long_ann, unit_groups, at_keys, **enrich_cfg)
    enrich["term_name"] = [term_names.get((a, t), "") for a, t in zip(enrich["ann_type"], enrich["term_id"])]
    tick("enrichment", t0)

    # ---- feature network and layout ------------------------------------------------------
    t0 = time.time()
    network_nodes = pd.Index(groups.index.astype(str))
    if len(run.edges):
        network_kind = "real"
        edges = run.edges.astype({"source": str, "target": str})
        edges = edges[edges["source"].isin(network_nodes) & edges["target"].isin(network_nodes)].reset_index(drop=True)
    else:
        network_kind = "knn"
        edges = net.knn_edges(run.z_selected.reindex(network_nodes).dropna(how="all"), k=int(cfg["network_k"]))
    # real networks: plain force-directed layout; derived networks: one cluster per group (the clustering's result)
    xy = net.layout(network_nodes, edges, seed=cfg["seed"]) if network_kind == "real" else \
        net.grouped_layout(groups.reindex(network_nodes), edges, seed=cfg["seed"])
    tick("network layout", t0)

    # ---- context: molecular families (mx) and genome neighbourhoods (tx/px); display only --------
    t0 = time.time()
    mol_edges, mol_family = cx.molecular_context(run.mx_network, all_ids)
    positions = cx.gene_positions(run.gene_coords, set(all_ids))
    gen_edges = cx.genomic_context(positions, int(cfg["genomic_window"]))
    context_edges = pd.concat([e for e in (mol_edges, gen_edges) if len(e)] or [mol_edges], ignore_index=True)
    tick("context", t0)

    # ---- detection ---------------------------------------------------------------------------
    cond_name, conditions = condition_labels(run.sample_metadata, spec, factor_types)
    detection, det_feat = detection_tables(run.datasets, conditions, float(cfg["condition_specific_rate"]))

    # ---- feature table ---------------------------------------------------------------------
    feats = pd.DataFrame(index=pd.Index(all_ids, name="feature_id"))
    feats["dtype"] = enr.dtype_of(feats.index)
    gene_coords = run.gene_coords.set_index("feature_id") if len(run.gene_coords) else None
    feats["display_name"] = (_display_names(run.annotations, run.dataset_names, gene_coords)
                             .reindex(feats.index).fillna(""))
    feats["group"] = groups.reindex(feats.index)
    feats["is_selected"] = feats.index.isin(run.z_selected.index)
    feats["is_noise"] = feats["group"].map(lambda g: md.is_noise_label(g) if isinstance(g, str) else False)
    n_terms = long_ann.groupby("feature_id").size()
    feats["n_terms"] = n_terms.reindex(feats.index).fillna(0).astype(int)
    feats["is_annotated"] = feats["n_terms"] > 0
    feats["kME"] = kme.reindex(feats.index)
    feats[["x", "y"]] = xy.reindex(feats.index)
    degree = pd.concat([edges["source"], edges["target"]]).value_counts() if len(edges) else pd.Series(dtype=int)
    feats["degree"] = degree.reindex(feats.index).fillna(0).astype(int).where(feats.index.isin(network_nodes))
    if not log_all.empty:
        feats["mean_log_abundance"] = mean_abundance.reindex(feats.index)
        feats["sd_log_abundance"] = log_all.std(axis=1).reindex(feats.index)
    for col in ("mz", "rt", "library_score", "compound_hit", "compound_hit_rank", "formula", "formula_source"):
        if col in msinfo:
            feats[col] = msinfo[col].reindex(feats.index)
    feats["mol_family"] = mol_family.reindex(feats.index)
    feats["locus"] = cx.locus_text(positions).reindex(feats.index)
    u = units.set_index("feature_id")
    feats["compound_key"] = u["compound_key"].reindex(feats.index).fillna("")
    feats["duplicate_of"] = u["duplicate_of"].reindex(feats.index).fillna("")
    a = adducts.set_index("feature_id")
    for col in ("adduct_of", "adduct_relation"):
        feats[col] = a[col].reindex(feats.index).fillna("") if len(a) else ""
    feats["detection_rate"] = det_feat["detection_rate"].reindex(feats.index) if len(det_feat) else np.nan
    feats["condition_specific"] = det_feat["condition_specific"].reindex(feats.index).fillna(False).astype(bool) \
        if len(det_feat) else False
    feats = feats.reset_index()

    # ---- group table ---------------------------------------------------------------------
    gsize = groups.value_counts()
    gt = pd.DataFrame({"group": gsize.index.astype(str), "size": gsize.to_numpy()})
    dcounts = feats.dropna(subset=["group"]).groupby(["group", "dtype"]).size().unstack(fill_value=0)
    for ds in dcounts.columns:
        gt[f"n_{ds}"] = gt["group"].map(dcounts[ds]).fillna(0).astype(int).to_numpy()
    ann_frac = feats.dropna(subset=["group"]).groupby("group")["is_annotated"].mean()
    gt["frac_annotated"] = gt["group"].map(ann_frac).to_numpy()
    gt["is_noise"] = gt["group"].map(md.is_noise_label)
    gt = gt.merge(ginfo.rename_axis("group").reset_index(), on="group", how="left")
    best = _best_set_results(out, "group")
    if not best.empty:
        gt["best_variable"] = gt["group"].map(best["variable"])
        gt["best_contrast"] = gt["group"].map(best["contrast"])
        gt["best_padj"] = gt["group"].map(best["padj"])
    sig = enrich[enrich["padj"] < cfg["fdr"]]
    gt["n_enriched_terms"] = gt["group"].map(sig.groupby("group").size()).fillna(0).astype(int)
    gt = gt.sort_values("size", ascending=False).reset_index(drop=True)

    # ---- term table ------------------------------------------------------------------------
    tt = long_ann.groupby(["ann_type", "term_id"]).agg(term_name=("term_name", "first"),
                                                      n_features=("feature_id", "nunique")).reset_index()
    lg = long_ann.assign(group=groups.reindex(long_ann["feature_id"]).to_numpy(),
                         dtype=enr.dtype_of(long_ann["feature_id"]))
    tt = tt.merge(lg.dropna(subset=["group"]).groupby(["ann_type", "term_id"])["feature_id"].nunique()
                  .rename("n_grouped").reset_index(), on=["ann_type", "term_id"], how="left")
    dt = lg.groupby(["ann_type", "term_id", "dtype"]).size().unstack(fill_value=0)
    for ds in dt.columns:
        tt[f"n_{ds}"] = pd.MultiIndex.from_frame(tt[["ann_type", "term_id"]]).map(dt[ds].to_dict()).fillna(0).astype(int)
    tt["n_dtypes"] = (tt[[f"n_{ds}" for ds in dt.columns]] > 0).sum(axis=1).astype(int) if len(dt.columns) else 0
    tt = tt.merge(spread, on=["ann_type", "term_id"], how="left")
    tt["n_grouped"] = tt["n_grouped"].fillna(0).astype(int)
    label_of = {a.key: a.label for a in ann_types}
    tt["ann_label"] = tt["ann_type"].map(label_of)
    tt["entity_id"] = tt["ann_type"] + "::" + tt["term_id"]
    tt["is_tested"] = tt["entity_id"].isin(set(tpairs["entity_id"]))
    tt = tt.merge(covariation, on="entity_id", how="left")
    tbest = _best_set_results(out, "term")
    if not tbest.empty:
        tt["best_contrast"] = tt["entity_id"].map(tbest["variable"] + ": " + tbest["contrast"])
        tt["best_padj"] = tt["entity_id"].map(tbest["padj"])

    # ---- how groups were formed (non-network methods) ------------------------------------------
    t0 = time.time()
    method = run_info.get("grouping_method")
    centroids = run.z_selected.reindex(groups.index).groupby(groups).mean()
    native = None
    try:
        if method == "hierarchical_clustering":
            native = structure.hierarchical_dendrogram(run.structure_dir, groups, centroids)
        elif method == "wgcna":
            native = structure.wgcna_dendrogram(run.structure_dir, groups)
        elif method == "hdbscan":
            native = structure.hdbscan_tree(run.structure_dir, groups, run.z_selected, run_info.get("grouping_params"))
    except Exception as exc:
        log.warning(f"Clustering tree view unavailable: {exc}")
    sim = structure.sample_similarity(run.z_selected)
    tick("structure", t0)

    # ---- write -------------------------------------------------------------------------------
    t0 = time.time()
    samples = run.metadata.copy()
    samples.index = samples.index.astype(str)
    samples = samples.drop(columns=[c for c in samples.columns
                                    if any(c == d or str(c).startswith(f"{d}_") for d in run.dataset_names)])
    samples = samples.join(sample_coords).rename_axis("sample_id").reset_index()
    _write(samples, out, "samples")
    _write(sim.rename_axis("sample_id").reset_index(), out, "sample_similarity")
    _write(feats, out, "features")
    _write(run.z_all.astype("float32").rename_axis("feature_id").reset_index(), out, "abundance_z")
    if not log_all.empty:
        _write(log_all.astype("float32").rename_axis("feature_id").reset_index(), out, "abundance_log")
    smeta = run.sample_metadata.drop(columns=[c for c in run.sample_metadata.columns
                                              if any(c == d or str(c).startswith(f"{d}_") for d in run.dataset_names)])
    smeta = smeta.assign(condition=conditions.reindex(smeta.index))
    _write(smeta.rename_axis("sample_id").reset_index(drop=False), out, "sample_metadata")
    _write(long_ann, out, "annotations_long")
    _write(gt, out, "groups")
    _write(E.rename_axis("group").reset_index(), out, "group_eigengenes")
    _write(T.rename_axis("entity_id").reset_index(), out, "term_eigengenes")
    _write(tt, out, "terms")
    _write(enrich, out, "enrichment")
    _write(edges, out, "feature_edges")
    _write(context_edges, out, "context_edges")
    _write(positions, out, "gene_coords")
    _write(detection, out, "detection")
    for name, tab in lf_tables.items():
        _write(tab, out, name)
    with open(os.path.join(out, "native_structure.json"), "w") as fh:
        json.dump(native, fh)
    tick("write", t0)

    variables: List[str] = []
    for key in _comparison_keys(models):
        if key[0] not in variables:
            variables.append(key[0])
    comparisons = []
    for key in _comparison_keys(models):
        cs = {ds: _comparison(m, key) for ds, m in models.items()}
        c = next(v for v in cs.values() if v is not None)
        comparisons.append({"variable": key[0], "label": key[1], "kind": c.kind, "df": c.df, "named": c.named,
                            "meaning": c.meaning,
                            "datasets": [ds for ds, v in cs.items() if v is not None],
                            "between_units": {ds: rep for ds, v in cs.items() if v is not None
                                              for rep in [between_unit_replication(models[ds], v)] if rep}})
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "analysis_dir": os.path.abspath(analysis_dir),
        **run_info,
        "grouping_params": run_info.get("grouping_params", {}),
        "dataset_names": run.dataset_names,
        "n_samples": int(run.z_all.shape[1]),
        "sample_ids": [str(c) for c in run.z_all.columns],
        "n_features": int(len(all_ids)),
        "n_selected": int(run.z_selected.shape[0]),
        "n_grouped": int(len(groups)),
        "n_groups": int((~gt["is_noise"]).sum()),
        "n_noise": int(gt.loc[gt["is_noise"], "size"].sum()),
        "design": model_spec.to_dict(),
        "design_hash": design_hash(design_config),
        "factor_types": factor_types,
        "variables": variables,
        "comparisons": comparisons,
        "skipped_comparisons": skipped,
        "models": {ds: {"method": m.method, "n_features": int(len(m.features)), "n_samples": int(m.design.n),
                        "coefficients": m.design.coef_names, "df_residual": int(m.design.df_residual),
                        "block": m.design.block_label() or None,
                        "n_blocks": int(len(set(m.design.block_ids))) if m.design.block_ids is not None else None,
                        "block_correlation": round(m.rho, 4) if m.design.block_ids is not None else None,
                        "df_prior": None if not np.isfinite(m.fit.df_prior) else round(float(m.fit.df_prior), 2)}
                   for ds, m in models.items()},
        "set_tests": set_summary,
        "latent_factors": lf_summary,
        "condition_column": cond_name,
        "counting_units": {"n_compound_duplicates": int(len(duplicates)), "n_adduct_flags": int(len(adducts))},
        "enrichment_settings": enrich_cfg,
        "enrichment_family": enrich_family,
        "term_covariation": {"n_random_sets": cov.N_RANDOM, "percentile": cov.COVARY_PERCENTILE,
                             "min_set_size": int(cfg["min_set_size"]),
                             "by_type": cov.covariation_summary(covariation, tt[["entity_id", "n_dtypes"]])},
        "outlier_filter": outlier_settings(datasets_config, run.dataset_names),
        "mx_input": mx_input_summary(datasets_config, run.dataset_names),
        "sample_pca_explained": explained,
        "annotation_types": annot.ann_types_summary(ann_types),
        "network": {"kind": network_kind, "n_nodes": int(len(network_nodes)), "n_edges": int(len(edges)),
                    "k": int(cfg["network_k"]) if network_kind == "knn" else None},
        "native_structure": (native or {}).get("kind"),
        "context": {
            "molecular": {"n_edges": int(len(mol_edges)), "n_features": int(mol_family.notna().sum()),
                          "n_families": int(mol_family.nunique())},
            "genomic": {"n_genes": int(len(positions)), "n_features": int(positions["in_data"].sum()) if len(positions)
                        else 0, "n_pairs": int(len(gen_edges)), "window": int(cfg["genomic_window"])},
        },
        "n_tests": writer.tests,
        "config": cfg,
        "timings_sec": timings,
        "build_seconds": round(time.time() - t_start, 1),
        "sources": run.sources,
    }
    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    log.info(f"[explorer] bundle written to {out} in {manifest['build_seconds']}s")
    return out


def _latent_summary(lf, assoc: pd.DataFrame, design_r2: pd.DataFrame, sets: pd.DataFrame, info: dict,
                    fdr: float) -> dict:
    """Manifest entry for the latent factors: training settings, and per factor its class,
    stability, variance explained per data type, design R2 and strongest association."""
    var = lf.variance
    dtypes = [c for c in var.columns if c not in ("factor_class", "stability")]
    factors = []
    for f in lf.factors.columns:
        a = assoc[assoc["entity_id"] == f].sort_values("p") if len(assoc) else assoc
        d = design_r2[design_r2["factor"] == f].set_index("term")["r2"] if len(design_r2) else pd.Series(dtype=float)
        st_ = var.at[f, "stability"] if "stability" in var.columns else np.nan
        factors.append({
            "factor": f, "factor_class": str(var.at[f, "factor_class"]),
            "stability": None if pd.isna(st_) else round(float(st_), 3),
            "r2": {ds: round(float(var.at[f, ds]), 4) for ds in dtypes},
            "design_r2": None if "design (all terms)" not in d else round(float(d["design (all terms)"]), 3),
            "best_variable": None if a.empty else a.iloc[0]["variable"],
            "best_contrast": None if a.empty else a.iloc[0]["contrast"],
            "best_padj": None if a.empty else float(a.iloc[0]["padj"]),
            "n_terms_significant": int(((sets["factor"] == f) & (sets["padj"] < fdr)).sum()) if len(sets) else 0,
        })
    return {"available": True, "training": {k: v for k, v in lf.info.items() if k != "settings"},
            "settings": lf.info.get("settings", {}), "tests": info, "dtypes": dtypes, "factors": factors}


def _best_set_results(bundle_dir: str, entity_type: str) -> pd.DataFrame:
    """Most significant set-test result per group/term (joint scope preferred when present)."""
    import duckdb
    path = os.path.join(bundle_dir, "associations.parquet")
    df = duckdb.execute(
        "SELECT entity_id, variable, contrast, padj, dtype FROM read_parquet(?) WHERE entity_type = ? AND test = ?",
        [path, entity_type, SET_TEST[entity_type]]).fetchdf()
    if df.empty:
        return df
    df["_joint"] = df["dtype"] != JOINT
    return df.sort_values(["_joint", "padj"]).drop_duplicates("entity_id").set_index("entity_id")
