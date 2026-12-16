"""What the shared latent factors mean (MOFA+ outputs of the ``latent_factors`` stage).

* Factor vs design: one GLS fit per factor with the design and that factor's own REML
  within-block correlation; ordinary (unmoderated) t/F tests with between-within degrees of
  freedom (Schluchter & Elashoff 1990); BH across factors within each comparison.
* Variance of each factor explained by the design: full-model R2, the unique share of each
  model term with its interactions (hierarchical drop-one), and the share of the block (e.g.
  culture) beyond the design.
* Weights: each factor's feature weights, standardized within each data type, for the table of the
  features with the largest weights.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from tools import design as dz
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
    out = {"design (all model terms)": 1 - full / ss_tot}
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
