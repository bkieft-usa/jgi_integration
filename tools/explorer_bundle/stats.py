"""Linear models with empirical-Bayes variance moderation for the explorer bundle.

The methods of the limma package, implemented here in numpy from the published papers and
checked numerically against R/limma (``tests/fixtures/make_limma_reference.R``):

* linear model per feature, with per-observation precision weights and generalized least
  squares for repeated measures (``lm_fit``);
* repeated measures: one consensus within-block correlation estimated by REML across features
  (``duplicate_correlation``; Smyth, Michaud & Scott 2005, Bioinformatics 21:2067);
* empirical-Bayes moderation of the residual variances, with a prior that follows mean
  abundance ("limma-trend") (``squeeze_var``; Smyth 2004, Stat Appl Genet Mol Biol 3:3;
  Law et al. 2014, Genome Biol 15:R29);
* voom precision weights for RNA-seq counts (``voom``; Law et al. 2014);
* moderated t (one contrast) and moderated F (several contrasts) tests (``contrast_test``).

Features may have missing values: they are fitted on their observed samples, with their own
residual degrees of freedom.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import linalg, special, stats


# ---- multiple testing ----------------------------------------------------------------

def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values; NaNs are left as NaN."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = ok.sum()
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.clip(ranked, 0, 1)
    out[ok] = adj
    return out


# ---- empirical Bayes -----------------------------------------------------------------

def _logmdigamma(x):
    return np.log(x) - special.digamma(x)


def trigamma_inverse(y: float) -> float:
    """Solve trigamma(x) = y by Newton iteration (as limma's trigammaInverse)."""
    if y > 1e7:
        return 1.0 / np.sqrt(y)
    if y < 1e-6:
        return 1.0 / y
    x = 0.5 + 1.0 / y
    for _ in range(50):
        tri = special.polygamma(1, x)
        dif = tri * (1 - tri / y) / special.polygamma(2, x)
        x += dif
        if -dif / x < 1e-8:
            break
    return float(x)


def natural_spline_basis(x: np.ndarray, df: int):
    """Natural cubic spline basis with an intercept (the space of R's ``splines::ns(x, df,
    intercept=TRUE)``: boundary knots at the range, ``df - 2`` interior knots at quantiles).
    Returns a function evaluating the basis at new points (linear beyond the boundary)."""
    x = np.asarray(x, dtype=float)
    lo, hi = float(x.min()), float(x.max())
    span = hi - lo if hi > lo else 1.0
    inner = np.quantile(x, np.linspace(0, 1, df)[1:-1]) if df > 2 else np.array([])
    knots = (np.concatenate([[lo], inner, [hi]]) - lo) / span

    def basis(z):
        t = (np.asarray(z, dtype=float) - lo) / span
        K = len(knots)
        if K == 2:
            return np.column_stack([np.ones_like(t), t])

        def d(k):
            den = knots[-1] - knots[k]
            if den <= 0:
                return np.zeros_like(t)
            return (np.clip(t - knots[k], 0, None) ** 3 - np.clip(t - knots[-1], 0, None) ** 3) / den

        dK = d(K - 2)
        return np.column_stack([np.ones_like(t), t] + [d(k) - dK for k in range(K - 2)])

    return basis


def fit_fdist(x: np.ndarray, df1, covariate: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
    """Moment estimation of the scaled F distribution of the residual variances ``x``.

    Returns ``(scale, df2)``: the prior variance (one value, or one per feature when a
    covariate - mean abundance - is given) and the prior degrees of freedom (``inf`` when
    the variances are no more dispersed than chance)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    df1 = np.broadcast_to(np.asarray(df1, dtype=float), (n,)).copy()
    if n == 0:
        return np.array([]), np.nan
    ok = np.isfinite(df1) & (df1 > 1e-15) & np.isfinite(x) & (x > -1e-15)
    nok = int(ok.sum())
    if nok == 0:
        return np.full(n, np.nan), np.nan
    if nok == 1:
        return np.full(n, x[ok][0]), 0.0
    if covariate is not None:
        covariate = np.asarray(covariate, dtype=float)
        splinedf = 1 + (nok >= 3) + (nok >= 6) + (nok >= 30)
        splinedf = min(splinedf, len(np.unique(covariate[ok])))
        if splinedf < 2:
            covariate = None
    xo = np.maximum(x[ok], 0)
    m = np.median(xo)
    if m == 0:
        m = 1.0
    xo = np.maximum(xo, 1e-5 * m)
    e = np.log(xo) + _logmdigamma(df1[ok] / 2)
    if covariate is None:
        emean = np.full(n, e.mean())
        evar = float(((e - e.mean()) ** 2).sum() / (nok - 1))
    else:
        basis = natural_spline_basis(covariate[ok], splinedf)
        B = basis(covariate[ok])
        coef, _, rank, _ = np.linalg.lstsq(B, e, rcond=None)
        resid = e - B @ coef
        evar = float((resid ** 2).sum() / (nok - rank))
        emean = basis(covariate) @ coef
    evar -= float(np.mean(special.polygamma(1, df1[ok] / 2)))
    if evar > 0:
        df2 = 2 * trigamma_inverse(evar)
        s20 = np.exp(emean - _logmdigamma(df2 / 2))
    else:
        df2 = np.inf
        s20 = np.full(n, xo.mean()) if covariate is None else np.exp(emean)
    return s20, float(df2)


def squeeze_var(var: np.ndarray, df, covariate: Optional[np.ndarray] = None):
    """Posterior variances ``(var_post, df_prior, var_prior)``."""
    var = np.asarray(var, dtype=float)
    df = np.broadcast_to(np.asarray(df, dtype=float), var.shape)
    s20, d0 = fit_fdist(var, df, covariate)
    return _squeeze(var, df, s20, d0), d0, s20


def _squeeze(var, df, s20, d0):
    var = np.asarray(var, dtype=float)
    df = np.broadcast_to(np.asarray(df, dtype=float), var.shape)
    s20 = np.broadcast_to(np.asarray(s20, dtype=float), var.shape)
    if not np.isfinite(d0):
        return s20.copy()
    with np.errstate(invalid="ignore"):
        post = (df * var + d0 * s20) / (df + d0)
    bad = ~np.isfinite(var) | (df <= 0)
    return np.where(bad, s20, post)


# ---- linear model --------------------------------------------------------------------

def block_correlation_matrix(block: np.ndarray, rho: float) -> np.ndarray:
    block = np.asarray(block)
    same = block[:, None] == block[None, :]
    C = np.where(same, rho, 0.0)
    np.fill_diagonal(C, 1.0)
    return C


@dataclass
class LinearFit:
    coef: np.ndarray             # G x p
    cov_unscaled: np.ndarray     # G x p x p  ((X' V^-1 X)^- per feature)
    sigma2: np.ndarray           # G residual variances
    df_residual: np.ndarray      # G
    amean: np.ndarray            # G mean of observed values
    n_obs: np.ndarray            # G
    pattern: np.ndarray          # G index into ``projections``
    projections: List[np.ndarray]  # pinv(X_obs) X_obs per missingness pattern
    design: np.ndarray
    correlation: float = 0.0
    # empirical Bayes
    s2_post: Optional[np.ndarray] = None
    s2_prior: Optional[np.ndarray] = None
    df_prior: float = np.nan
    df_total: Optional[np.ndarray] = None


def _patterns(missing: np.ndarray):
    if not missing.any():
        return np.zeros((1, missing.shape[1]), bool), np.zeros(missing.shape[0], int)
    pats, inv = np.unique(missing, axis=0, return_inverse=True)
    return pats, inv.ravel()


def lm_fit(Y: np.ndarray, X: np.ndarray, weights: Optional[np.ndarray] = None,
           block: Optional[np.ndarray] = None, correlation: float = 0.0, chunk: int = 4000) -> LinearFit:
    """Fit ``Y`` (features x samples) on design ``X`` (samples x p), feature by feature.

    ``weights``: precision weights (features x samples). ``block``/``correlation``: samples in
    the same block are correlated (generalized least squares)."""
    Y = np.asarray(Y, dtype=float)
    G, n = Y.shape
    p = X.shape[1]
    missing = ~np.isfinite(Y)
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        missing |= ~(weights > 0)
    pats, inv = _patterns(missing)
    coef = np.full((G, p), np.nan)
    cov = np.full((G, p, p), np.nan)
    sigma2 = np.full(G, np.nan)
    dfr = np.zeros(G)
    projections = []
    with np.errstate(invalid="ignore"):
        amean = np.nanmean(np.where(missing, np.nan, Y), axis=1)
    n_obs = (~missing).sum(axis=1)
    for k, pat in enumerate(pats):
        rows = np.flatnonzero(inv == k)
        obs = ~pat
        Xo = X[obs]
        projections.append(np.linalg.pinv(Xo) @ Xo if obs.any() else np.zeros((p, p)))
        if obs.sum() == 0:
            continue
        rank = np.linalg.matrix_rank(Xo)
        dof = obs.sum() - rank
        Linv = None
        if block is not None and correlation != 0.0:
            Lc = np.linalg.cholesky(block_correlation_matrix(block[obs], correlation))
            Linv = linalg.solve_triangular(Lc, np.eye(obs.sum()), lower=True)
        for s in range(0, len(rows), chunk):
            r = rows[s:s + chunk]
            Yo = Y[np.ix_(r, obs)]
            if weights is None:
                Xw = Xo if Linv is None else Linv @ Xo
                Yw = Yo if Linv is None else Yo @ Linv.T
                A = np.linalg.pinv(Xw.T @ Xw)
                B = Yw @ Xw @ A
                res = Yw - B @ Xw.T
                cov[r] = A
            else:
                sw = np.sqrt(weights[np.ix_(r, obs)])
                Xw = sw[:, :, None] * Xo[None, :, :]
                Yw = sw * Yo
                if Linv is not None:
                    Xw = np.einsum("ab,gbp->gap", Linv, Xw)
                    Yw = Yw @ Linv.T
                XtX = np.einsum("gni,gnj->gij", Xw, Xw)
                A = np.linalg.pinv(XtX)
                B = np.einsum("gij,gj->gi", A, np.einsum("gni,gn->gi", Xw, Yw))
                res = Yw - np.einsum("gni,gi->gn", Xw, B)
                cov[r] = A
            coef[r] = B
            dfr[r] = dof
            if dof > 0:
                sigma2[r] = (res ** 2).sum(axis=1) / dof
    return LinearFit(coef, cov, sigma2, dfr, amean, n_obs, inv, projections, X, correlation)


def ebayes(fit: LinearFit, trend: bool = True) -> LinearFit:
    """Moderate the residual variances (limma eBayes; ``trend``: prior follows mean abundance)."""
    post, d0, s20 = squeeze_var(fit.sigma2, fit.df_residual, fit.amean if trend else None)
    fit.s2_post, fit.df_prior, fit.s2_prior = post, d0, np.broadcast_to(s20, post.shape).copy()
    pooled = float(np.nansum(fit.df_residual))
    fit.df_total = np.minimum(fit.df_residual + (d0 if np.isfinite(d0) else np.inf), pooled)
    return fit


def contrast_test(fit: LinearFit, L: np.ndarray):
    """Moderated test of ``L @ beta = 0`` for every feature.

    One row: ``(effect, t, p)``. Several rows: ``(nan, F, p)``. Features for which the
    contrast is not estimable (missing samples) get NaN."""
    L = np.atleast_2d(np.asarray(L, dtype=float))
    q = L.shape[0]
    est = fit.coef @ L.T                                        # G x q
    V = np.einsum("qi,gij,rj->gqr", L, fit.cov_unscaled, L)    # G x q x q
    estimable = np.array([np.allclose(L @ P, L, atol=1e-8) for P in fit.projections])[fit.pattern]
    s2 = fit.s2_post
    with np.errstate(divide="ignore", invalid="ignore"):
        if q == 1:
            se = np.sqrt(V[:, 0, 0] * s2)
            t = est[:, 0] / se
            p = 2 * stats.t.sf(np.abs(t), fit.df_total)
            out = (np.where(estimable, est[:, 0], np.nan), np.where(estimable, t, np.nan),
                   np.where(estimable, p, np.nan))
        else:
            Vinv = np.linalg.pinv(V)
            quad = np.einsum("gq,gqr,gr->g", est, Vinv, est)
            F = quad / (q * s2)
            p = stats.f.sf(F, q, fit.df_total)
            out = (np.full(len(F), np.nan), np.where(estimable, F, np.nan), np.where(estimable, p, np.nan))
    return out


# ---- repeated measures -----------------------------------------------------------------

def trimmed_mean(x: np.ndarray, trim: float = 0.15) -> float:
    x = np.sort(np.asarray(x, dtype=float)[np.isfinite(x)])
    n = len(x)
    if n == 0:
        return np.nan
    lo = int(np.floor(n * trim))
    return float(x[lo:n - lo].mean()) if n - 2 * lo > 0 else float(np.median(x))


def duplicate_correlation(Y: np.ndarray, X: np.ndarray, block: np.ndarray, weights: Optional[np.ndarray] = None,
                          trim: float = 0.15, n_grid: int = 121, chunk: int = 2000):
    """Consensus correlation between samples of the same block.

    For each feature, the REML estimate of the intra-block correlation is found on a grid
    (refined by parabolic interpolation on the Fisher-z scale); the consensus is the
    back-transformed trimmed mean of the Fisher-z values (Smyth, Michaud & Scott 2005).
    Returns ``(consensus, per-feature rho)``."""
    Y = np.asarray(Y, dtype=float)
    block = np.asarray(block).astype(str)
    G, n = Y.shape
    p = X.shape[1]
    max_size = int(pd.Series(block).value_counts().max())
    rhomin, rhomax = 1.0 / (1 - max_size) + 0.01, 0.99
    zgrid = np.linspace(np.arctanh(rhomin), np.arctanh(rhomax), n_grid)
    missing = ~np.isfinite(Y)
    if weights is not None:
        missing |= ~(np.asarray(weights) > 0)
    pats, inv = _patterns(missing)
    rho = np.full(G, np.nan)
    for k, pat in enumerate(pats):
        obs = ~pat
        rows = np.flatnonzero(inv == k)
        nobs = int(obs.sum())
        nblocks = len(np.unique(block[obs]))
        Xo = X[obs]
        rank = np.linalg.matrix_rank(Xo)
        if not (nobs > p + 2 and 1 < nblocks < nobs - 1) or rank < p:
            continue
        dof = nobs - p
        for s in range(0, len(rows), chunk):
            r = rows[s:s + chunk]
            Yo = Y[np.ix_(r, obs)]
            sw = np.sqrt(np.asarray(weights)[np.ix_(r, obs)]) if weights is not None else None
            ll = np.empty((len(r), n_grid))
            for gi, z in enumerate(zgrid):
                Lc = np.linalg.cholesky(block_correlation_matrix(block[obs], np.tanh(z)))
                logdet_c = 2 * np.log(np.diag(Lc)).sum()
                if sw is None:
                    Xw = linalg.solve_triangular(Lc, Xo, lower=True)
                    Yw = linalg.solve_triangular(Lc, Yo.T, lower=True)          # nobs x g
                    Q, R = np.linalg.qr(Xw)
                    res = Yw - Q @ (Q.T @ Yw)
                    rss = (res ** 2).sum(axis=0)
                    logdet_x = 2 * np.log(np.abs(np.diag(R))).sum()
                else:
                    Linv = linalg.solve_triangular(Lc, np.eye(nobs), lower=True)
                    Xw = np.einsum("ab,gbp->gap", Linv, sw[:, :, None] * Xo[None])
                    Yw = (sw * Yo) @ Linv.T
                    Q, R = np.linalg.qr(Xw)
                    res = Yw - np.einsum("gnp,gp->gn", Q, np.einsum("gnp,gn->gp", Q, Yw))
                    rss = (res ** 2).sum(axis=1)
                    logdet_x = 2 * np.log(np.abs(np.diagonal(R, axis1=1, axis2=2))).sum(axis=1)
                with np.errstate(divide="ignore"):
                    ll[:, gi] = -0.5 * (dof * np.log(rss / dof) + logdet_c + logdet_x)
            best = np.argmax(ll, axis=1)
            zb = zgrid[best].copy()
            inner = (best > 0) & (best < n_grid - 1)
            if inner.any():
                i = np.flatnonzero(inner)
                b = best[i]
                y0, y1, y2 = ll[i, b - 1], ll[i, b], ll[i, b + 1]
                den = y0 - 2 * y1 + y2
                h = zgrid[1] - zgrid[0]
                with np.errstate(divide="ignore", invalid="ignore"):
                    shift = np.where(den < 0, 0.5 * h * (y0 - y2) / den, 0.0)
                zb[i] = zgrid[b] + np.clip(shift, -h, h)
            rho[r] = np.tanh(zb)
    rho = np.clip(rho, rhomin, rhomax)
    consensus = float(np.tanh(trimmed_mean(np.arctanh(rho), trim)))
    return consensus, rho


# ---- unmoderated tests for a few series (latent factors) ---------------------------------

def between_columns(X: np.ndarray, block: np.ndarray) -> np.ndarray:
    """Columns of ``X`` that are constant within every block (between-block columns)."""
    codes = pd.factorize(np.asarray(block).astype(str))[0]
    out = np.ones(X.shape[1], dtype=bool)
    for b in range(codes.max() + 1):
        rows = X[codes == b]
        out &= np.ptp(rows, axis=0) < 1e-12
    return out


def between_within_df(X: np.ndarray, block: Optional[np.ndarray]) -> Tuple[int, int, np.ndarray]:
    """Denominator degrees of freedom by the between-within method (Schluchter & Elashoff 1990):
    ``n_blocks - rank(between-block columns)`` for effects constant within blocks and
    ``n - n_blocks - rank(within-block columns)`` for the rest. Without a block both are ``n - p``.
    Returns ``(df_between, df_within, between_mask)``."""
    n, p = X.shape
    rank = int(np.linalg.matrix_rank(X))
    if block is None:
        return n - rank, n - rank, np.zeros(p, dtype=bool)
    between = between_columns(X, block)
    n_blocks = int(len(set(np.asarray(block).astype(str))))
    r_b = int(np.linalg.matrix_rank(X[:, between])) if between.any() else 0
    return n_blocks - r_b, n - n_blocks - (rank - r_b), between


def contrast_df(L: np.ndarray, between: np.ndarray, df_between: int, df_within: int) -> int:
    """A contrast that involves any between-block coefficient gets the between-block df."""
    involved = np.any(np.abs(np.atleast_2d(L)) > 1e-12, axis=0)
    return df_between if bool((involved & between).any()) else df_within


def unmoderated_contrast_test(fit: LinearFit, L: np.ndarray, df: float):
    """Ordinary (not moderated) t/F test of ``L @ beta = 0`` with ``df`` denominator degrees of
    freedom, for a handful of series where an empirical Bayes prior cannot be estimated."""
    fit.s2_post = fit.sigma2.copy()
    fit.df_total = np.full(len(fit.sigma2), float(df) if df > 0 else np.nan)
    return contrast_test(fit, L)


# ---- voom ------------------------------------------------------------------------------

def voom(counts: np.ndarray, lib_size: np.ndarray, X: np.ndarray, block: Optional[np.ndarray] = None,
         correlation: float = 0.0, span: float = 0.5):
    """log2-CPM values and precision weights for counts (features x samples).

    ``lib_size`` is the effective library size of each sample. Returns ``(E, weights)``."""
    from statsmodels.nonparametric.smoothers_lowess import lowess

    counts = np.asarray(counts, dtype=float)
    lib_size = np.asarray(lib_size, dtype=float)
    E = np.log2((counts + 0.5) / (lib_size[None, :] + 1) * 1e6)
    fit = lm_fit(E, X, block=block, correlation=correlation)
    sx = fit.amean + np.mean(np.log2(lib_size + 1)) - np.log2(1e6)
    sy = np.sqrt(np.sqrt(fit.sigma2))
    keep = counts.sum(axis=1) > 0
    keep &= np.isfinite(sy)
    xs = sx[keep]
    sm = lowess(sy[keep], xs, frac=span, it=3, delta=0.01 * float(np.ptp(xs)), return_sorted=True)
    ux, idx = np.unique(sm[:, 0], return_inverse=True)
    uy = np.bincount(idx, weights=sm[:, 1]) / np.bincount(idx)
    fitted = fit.coef @ X.T
    fitted_count = 1e-6 * (2.0 ** fitted) * (lib_size[None, :] + 1)
    fitted_logcount = np.log2(fitted_count)
    w = 1.0 / np.interp(fitted_logcount, ux, uy) ** 4
    return E, w


# ---- set summaries (display only) ------------------------------------------------------

def eigengene(Z: np.ndarray) -> tuple:
    """First principal component of a set's (features x samples) z-scores, for display.

    Sign-aligned with the mean profile and scaled to unit variance. Returns
    ``(eigengene, variance_explained)``."""
    Z = np.nan_to_num(np.asarray(Z, dtype=float))
    if Z.shape[0] == 1:
        v = Z[0] - Z[0].mean()
        sd = v.std()
        return (v / sd if sd > 0 else v), 1.0
    Zc = Z - Z.mean(axis=1, keepdims=True)
    try:
        _, s, vt = np.linalg.svd(Zc, full_matrices=False)
    except np.linalg.LinAlgError:
        return Zc.mean(axis=0), np.nan
    pc = vt[0]
    if np.corrcoef(pc, Zc.mean(axis=0))[0, 1] < 0:
        pc = -pc
    sd = pc.std()
    pc = (pc - pc.mean()) / sd if sd > 0 else pc
    var_exp = float(s[0] ** 2 / (s ** 2).sum()) if (s ** 2).sum() > 0 else np.nan
    return pc, var_exp


def row_correlation(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation of each row of ``A`` with vector ``b``."""
    A = np.nan_to_num(np.asarray(A, dtype=float))
    Ac = A - A.mean(axis=1, keepdims=True)
    bc = b - b.mean()
    denom = np.sqrt((Ac ** 2).sum(axis=1) * (bc ** 2).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 0, Ac @ bc / denom, np.nan)
