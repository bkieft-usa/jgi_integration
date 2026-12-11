"""Set tests for knowledge-driven terms and data-driven groups.

Both tests use the same linear model as the feature tests, so they respect the design, the
contrasts and the repeated-measures block, and they allow for correlation between features of a
set (which ordinary per-feature counting ignores):

* ``fry`` - self-contained, directional test (H0: the set does not move up or down as a
  whole). Fast closed-form approximation to the ``roast`` rotation test (Wu et al. 2010,
  Bioinformatics 26:2176; limma ``fry``). Used for data-driven groups: few sets, formed by
  co-variation, where the question is whether the module as a whole responds.
* ``camera`` - competitive test (H0: the set responds no more than the other features),
  with the variance inflated for a small fixed inter-feature correlation (Wu & Smyth 2012,
  Nucleic Acids Res 40:e133; limma's default ``inter.gene.cor = 0.01``). Estimating the
  correlation of each set instead is very conservative: the estimate is noisy with few residual
  df and large positive estimates swamp the test. Used for knowledge-driven terms: thousands of
  overlapping sets, and it stays discriminating when the design shifts most features.

Implemented in numpy from the published methods and checked numerically against R/limma.
For repeated measures the data and design are whitened with the consensus within-block
correlation before the effects are computed (as limma's ``fry`` does; for ``camera`` this is
the same extension).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy import linalg, stats

from tools.explorer_bundle.stats import _squeeze, block_correlation_matrix, fit_fdist, squeeze_var


def contrast_as_last_coef(X: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Reparametrize design ``X`` so that its last coefficient equals ``c @ beta``."""
    c = np.asarray(c, dtype=float).reshape(-1)
    Qc, Rc = np.linalg.qr(c[:, None], mode="complete")
    D = X @ Qc
    D[:, 0] = D[:, 0] / Rc[0, 0]
    return np.column_stack([D[:, 1:], D[:, 0]])


def lm_effects(Y: np.ndarray, X: np.ndarray, c: np.ndarray, weights: Optional[np.ndarray] = None,
               block: Optional[np.ndarray] = None, correlation: float = 0.0, chunk: int = 1000) -> np.ndarray:
    """Effects matrix (features x (1 + residual df)): column 0 is the contrast effect divided
    by its unscaled standard error, the other columns are the residual effects."""
    Y = np.asarray(Y, dtype=float)
    if not np.isfinite(Y).all():
        raise ValueError("lm_effects needs complete rows")
    n, p = X.shape
    D = contrast_as_last_coef(X, c)
    Linv = None
    if block is not None and correlation != 0.0:
        Lc = np.linalg.cholesky(block_correlation_matrix(block, correlation))
        Linv = linalg.solve_triangular(Lc, np.eye(n), lower=True)
    if weights is None:
        Dw = D if Linv is None else Linv @ D
        Yw = Y if Linv is None else Y @ Linv.T
        Q, R = np.linalg.qr(Dw, mode="complete")
        eff = (Yw @ Q)[:, p - 1:]
        eff[:, 0] *= np.sign(R[p - 1, p - 1])
        return eff
    out = np.empty((Y.shape[0], n - p + 1))
    W = np.asarray(weights, dtype=float)
    for s in range(0, Y.shape[0], chunk):
        sw = np.sqrt(W[s:s + chunk])
        Dw = sw[:, :, None] * D[None]
        Yw = sw * Y[s:s + chunk]
        if Linv is not None:
            Dw = np.einsum("ab,gbp->gap", Linv, Dw)
            Yw = Yw @ Linv.T
        Q, R = np.linalg.qr(Dw, mode="complete")
        eff = np.einsum("gnm,gn->gm", Q, Yw)[:, p - 1:]
        eff[:, 0] *= np.sign(R[:, p - 1, p - 1])
        out[s:s + chunk] = eff
    return out


# ---- fry -------------------------------------------------------------------------------

def standardize_effects(effects: np.ndarray, covariate: Optional[np.ndarray] = None) -> np.ndarray:
    """Divide each feature's effects by a robust posterior standard deviation (limma fry,
    ``standardize="posterior.sd"``), so features on different scales (and data types) can be
    pooled in one set."""
    d = effects.shape[1] - 1
    nodes, wts = np.polynomial.legendre.leggauss(128)
    u, w = (nodes + 1) / 2, wts / 2
    eu2max = float(np.sum((d + 1) * u ** d * stats.chi2.ppf(u, 1) * w))
    sq = effects ** 2
    s2_robust = (sq.sum(axis=1) - sq.max(axis=1)) / (d + 1 - eu2max)
    s2 = sq[:, 1:].mean(axis=1)
    s20, d0 = fit_fdist(s2, d, covariate)
    s2_robust = _squeeze(s2_robust, 0.92 * d, s20, d0)
    return effects / np.sqrt(s2_robust)[:, None]


@dataclass
class SetResult:
    n: int
    statistic: float
    direction: str
    p: float


def fry(effects: np.ndarray, sets: Dict[str, np.ndarray]) -> Dict[str, SetResult]:
    """Directional fry on standardized effects for each set (row indices into ``effects``)."""
    d = effects.shape[1] - 1
    out = {}
    for name, idx in sets.items():
        E = effects[idx]
        if E.shape[0] == 0:
            continue
        mean = E.mean(axis=0)
        denom = np.sqrt(np.mean(mean[1:] ** 2))
        t = mean[0] / denom if denom > 0 else np.nan
        p = float(2 * stats.t.sf(abs(t), d)) if np.isfinite(t) else np.nan
        out[name] = SetResult(E.shape[0], float(t), "Up" if t >= 0 else "Down", p)
    return out


# ---- camera ----------------------------------------------------------------------------

def zscore_t_hill(x: np.ndarray, df) -> np.ndarray:
    """z-scores equivalent to t statistics (Hill 1970 approximation, as limma zscoreT)."""
    x = np.asarray(x, dtype=float)
    df = np.minimum(np.asarray(df, dtype=float), 1e100)
    A = df - 0.5
    B = 48 * A * A
    z = A * np.log1p(x / df * x)
    z = (((((-0.4 * z - 3.3) * z - 24) * z - 85.5) / (0.8 * z * z + 100 + B) + z + 3) / B + 1) * np.sqrt(z)
    return z * np.sign(x)


CAMERA_INTER_FEATURE_COR = 0.01   # limma camera's default inter.gene.cor


def camera_stat(effects: np.ndarray, covariate: Optional[np.ndarray] = None) -> np.ndarray:
    """camera's feature statistic: the moderated t of the contrast (``effects`` from ``lm_effects``;
    ``covariate`` for limma-trend) as an equivalent z-score. Statistics of several data types can be
    concatenated for a joint test."""
    unscaled = effects[:, 0]
    U = effects[:, 1:]
    d = U.shape[1]
    sigma2 = (U ** 2).mean(axis=1)
    post, d0, _ = squeeze_var(sigma2, d, covariate)
    modt = unscaled / np.sqrt(post)
    df_total = min(d + d0, len(unscaled) * d)
    return zscore_t_hill(modt, df_total)


def standardize_by_type(stat: np.ndarray) -> np.ndarray:
    """Centre and scale one data type's feature statistics before they are pooled with other data
    types' for a joint camera test, so each set is compared with the features of its own data types.
    Without it, a shift of a whole data type (e.g. most metabolites higher at one pH) makes any set
    rich in that data type look significant."""
    stat = np.asarray(stat, dtype=float)
    ok = np.isfinite(stat)
    if ok.sum() < 2:
        return stat
    sd = float(stat[ok].std(ddof=1))
    return (stat - stat[ok].mean()) / (sd if sd > 0 else 1.0)


def camera(stat: np.ndarray, sets: Dict[str, np.ndarray],
           correlation: float = CAMERA_INTER_FEATURE_COR) -> Dict[str, SetResult]:
    """Competitive test of each set (row indices into ``stat``): its mean statistic against the
    other features', with the variance of the set mean inflated by ``1 + (m - 1) * correlation``
    (limma ``camera`` with a preset ``inter.gene.cor``; t distribution with G - 2 df)."""
    stat = np.asarray(stat, dtype=float)
    G = len(stat)
    mean_stat = stat.mean()
    var_stat = stat.var(ddof=1)
    df_camera = G - 2
    out = {}
    for name, idx in sets.items():
        m = len(idx)
        m2 = G - m
        if m == 0 or m2 < 1:
            continue
        vif = max(1.0, 1 + (m - 1) * correlation)
        delta = G / m2 * (stat[idx].mean() - mean_stat)
        var_pooled = ((G - 1) * var_stat - delta ** 2 * m * m2 / G) / (G - 2)
        t = delta / np.sqrt(var_pooled * (vif / m + 1 / m2))
        down, up = stats.t.cdf(t, df_camera), stats.t.sf(t, df_camera)
        out[name] = SetResult(m, float(t), "Down" if down < up else "Up", float(2 * min(down, up)))
    return out
