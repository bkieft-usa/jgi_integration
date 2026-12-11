import logging
import re
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

log = logging.getLogger(__name__)
if not log.handlers:
    handler = logging.StreamHandler(sys.stdout)
    fmt = "\033[47m%(levelname)s - %(message)s\033[0m"
    handler.setFormatter(logging.Formatter(fmt))
    log.addHandler(handler)
    log.setLevel(logging.INFO)

DATA_TYPES = ("tx", "mx", "px")
INPUT_STATES = ("raw", "prenormalized")
PAIRINGS = ("paired", "unpaired")
NORMALIZATION_METHODS = ("auto", "median_of_ratios", "pqn", "median", "tic", "none")
IMPUTATION_METHODS = ("min_fraction",)
OUTLIER_FILTER_METHODS = ("grubbs", "none")
_DEFAULT_NORMALIZATION = {"tx": "median_of_ratios", "mx": "pqn", "px": "pqn"}
_DEFAULT_IMPUTATION = {"method": "min_fraction", "fraction": 2 / 3}
_REMOVED_IMPUTATION_KEYS = {"q", "tune_sigma", "seed"}    # MinProb, removed 2026-12-11
DEFAULT_OUTLIER_ALPHA = 0.01
OUTLIER_SAMPLE_SHARE_WARN = 0.2    # warn when one sample is the outlying replicate of more of the removed features
# Unpaired (condition-resolution) profiles are z-scored across k condition medians, leaving k - 2
# degrees of freedom: k = 2 makes every feature +-0.707, k = 3 puts every profile on one circle.
MIN_UNPAIRED_CONDITIONS = 4
RECOMMENDED_UNPAIRED_CONDITIONS = 8
_CHROMATOGRAPHY_POLARITY_RE = re.compile(r"_([^_]+)_(pos|neg)$")
_POLARITY_RE = re.compile(r"_(positive|negative|pos|neg)$")
# Metabolomics processing methods (datasets.mx.method). The method name is also the subfolder of
# raw_data/<mx dataset_dir>/ that holds its result files.
MX_METHOD_NAMES = {
    "standard": "JGI untargeted metabolomics (MZmine, GNPS2 FBMN library search)",
    "everything_bagel": "GNPS2 Everything Bagel",
}
MX_METHOD_QUANTITY = {"standard": "peak height", "everything_bagel": "peak area"}
MX_METHODS = tuple(MX_METHOD_NAMES)
DEFAULT_MX_METHOD = "standard"


def _check_choice(value: Any, choices: Tuple[str, ...], name: str) -> None:
    if value not in choices:
        raise ValueError(f"{name} must be one of {list(choices)}, got '{value}'.")


def mx_method(mx_config: Optional[dict]) -> str:
    """``datasets.mx.method`` (default ``standard``), checked against ``MX_METHODS``."""
    method = (mx_config or {}).get("method") or DEFAULT_MX_METHOD
    _check_choice(method, MX_METHODS, "datasets.mx.method")
    return method


def inspect_input(data: pd.DataFrame, data_type: str, input_state: str) -> Dict[str, Any]:
    """Validate the declared input_state and classify the value scale.

    ``detected_scale`` is ``linear`` (counts / intensities), ``log`` (log-transformed,
    e.g. voom log-CPM) or ``scaled`` (per-feature centered and unit variance).
    Raw input must be non-negative and linear; a contradiction raises ValueError.
    """

    _LOG_MAX_VALUE = 40.0
    _LOG_MAX_SKEW = 3.0

    _check_choice(data_type, DATA_TYPES, "data_type")
    _check_choice(input_state, INPUT_STATES, "input_state")

    X = data.apply(pd.to_numeric, errors="coerce").astype(float)
    values = X.to_numpy().ravel()
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("Input matrix contains no finite values.")

    frac_negative = float((finite < 0).mean())
    integer_like = bool(np.all(np.isclose(finite, np.round(finite))))
    vmax = float(finite.max())
    skew = float(stats.skew(finite)) if finite.std() > 0 else 0.0
    skew = 0.0 if np.isnan(skew) else skew
    row_mean = X.mean(axis=1)
    row_sd = X.std(axis=1)
    feature_centered = bool(abs(row_mean).median() < 0.05 and abs(row_sd.median() - 1.0) < 0.1)

    if feature_centered:
        scale = "scaled"
    elif frac_negative > 0:
        scale = "log"
    elif integer_like:
        scale = "linear"
    elif vmax <= _LOG_MAX_VALUE and skew < _LOG_MAX_SKEW:
        scale = "log"
    else:
        scale = "linear"

    report = {
        "data_type": data_type,
        "input_state": input_state,
        "n_features": int(X.shape[0]),
        "n_samples": int(X.shape[1]),
        "frac_nan": float(1 - finite.size / values.size),
        "frac_negative": frac_negative,
        "frac_zero": float((finite == 0).mean()),
        "min": float(finite.min()),
        "median": float(np.median(finite)),
        "max": vmax,
        "skew": skew,
        "integer_like": integer_like,
        "feature_centered": feature_centered,
        "detected_scale": scale,
    }

    if input_state == "raw":
        if frac_negative > 0:
            raise ValueError(
                f"{data_type}: input_state is 'raw' but {frac_negative:.1%} of values are negative. "
                "Set input_state: prenormalized if the data are already normalized/transformed."
            )
        if scale != "linear":
            raise ValueError(
                f"{data_type}: input_state is 'raw' but the values look {scale}-scaled "
                f"(max={vmax:.3g}, skew={skew:.2f}). Set input_state: prenormalized if appropriate."
            )
        if data_type == "tx" and not integer_like:
            log.warning("tx: raw counts are not integers (e.g. expected counts); proceeding.")
    else:
        log.info(
            f"{data_type}: prenormalized input detected as '{scale}' scale "
            f"(negative={frac_negative:.1%}, zero={report['frac_zero']:.1%}, "
            f"min={report['min']:.3g}, median={report['median']:.3g}, max={vmax:.3g}, skew={skew:.2f})."
        )
    return report


def filter_features(
    data: pd.DataFrame,
    input_state: str,
    presence_min_percent: Optional[float] = None,
    magnitude_min_mean: Optional[float] = None,
    dataset_name: str = "",
) -> pd.DataFrame:
    """Keep features detected (>0) in >= presence_min_percent% of samples and with mean raw value > magnitude_min_mean.

    Either threshold may be None to skip it. Never applied to prenormalized input.
    """
    if input_state == "prenormalized":
        if presence_min_percent is not None or magnitude_min_mean is not None:
            log.info(f"{dataset_name}: prenormalized input; skipping raw presence/magnitude filters.")
        return data
    keep = pd.Series(True, index=data.index)
    if presence_min_percent is not None:
        keep &= ((data > 0).mean(axis=1) * 100) >= presence_min_percent
    if magnitude_min_mean is not None:
        keep &= data.mean(axis=1) > magnitude_min_mean
    out = data.loc[keep.to_numpy()]
    log.info(f"{dataset_name}: raw filters kept {out.shape[0]} of {data.shape[0]} features.")
    return out


def _center_factors(sf: pd.Series) -> pd.Series:
    bad = ~np.isfinite(sf.to_numpy(dtype=float)) | (sf.to_numpy(dtype=float) <= 0)
    if bad.any():
        raise ValueError(f"Could not estimate a valid size factor for samples: {list(sf.index[bad])}")
    return sf / np.exp(np.log(sf).mean())


def median_of_ratios_size_factors(counts: pd.DataFrame, min_features: int = 1) -> pd.Series:
    """DESeq2-style size factors from features positive in all samples (poscounts-style fallback)."""
    X = counts.where(counts > 0)
    all_pos = X.notna().all(axis=1)
    if all_pos.sum() >= min_features:
        use = X.loc[all_pos]
    else:
        log.warning("Few features are positive in all samples; using positive-only geometric means.")
        use = X.loc[X.notna().mean(axis=1) >= 0.5]
        if use.shape[0] < min_features:
            use = X.loc[X.notna().any(axis=1)]
    logx = np.log(use)
    ratios = logx.sub(logx.mean(axis=1), axis=0)
    return _center_factors(np.exp(ratios.median(axis=0)))


def pqn_size_factors(data: pd.DataFrame, min_detect_fraction: float = 0.5) -> pd.Series:
    """Probabilistic quotient normalization factors; zeros are treated as missing."""
    X = data.where(data > 0)
    use = X.loc[X.notna().mean(axis=1) >= min_detect_fraction]
    if use.empty:
        use = X.loc[X.notna().any(axis=1)]
    quotients = use.div(use.median(axis=1), axis=0)
    return _center_factors(quotients.median(axis=0))


def median_size_factors(data: pd.DataFrame) -> pd.Series:
    return _center_factors(data.where(data > 0).median(axis=0))


def tic_size_factors(data: pd.DataFrame) -> pd.Series:
    return _center_factors(data.where(data > 0).sum(axis=0))


_SIZE_FACTOR_FUNCS = {
    "median_of_ratios": median_of_ratios_size_factors,
    "pqn": pqn_size_factors,
    "median": median_size_factors,
    "tic": tic_size_factors,
}


def _feature_groups(index: pd.Index, data_type: str) -> Dict[str, np.ndarray]:
    """Boolean masks per normalization group; MX uses chromatography/polarity suffixes."""
    labels = np.array(["all"] * len(index), dtype=object)
    if data_type == "mx":
        for i, name in enumerate(index.astype(str)):
            chrom_match = _CHROMATOGRAPHY_POLARITY_RE.search(name)
            if chrom_match:
                chrom, polarity = chrom_match.groups()
                labels[i] = f"{chrom}_{'positive' if polarity == 'pos' else 'negative'}"
                continue
            m = _POLARITY_RE.search(name)
            if m:
                labels[i] = {"pos": "positive", "neg": "negative"}.get(
                    m.group(1), m.group(1)
                )
    return {g: labels == g for g in pd.unique(labels)}


def normalize_samples(
    data: pd.DataFrame, method: str = "auto", data_type: str = "tx"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Divide each sample by its size factor. Returns (normalized, size_factors[samples x groups])."""
    _check_choice(method, NORMALIZATION_METHODS, "normalization_method")
    if method == "auto":
        method = _DEFAULT_NORMALIZATION[data_type]
    X = data.astype(float)
    if method == "none":
        return X.copy(), pd.DataFrame({"all": 1.0}, index=X.columns)
    values = X.to_numpy().copy()
    factors = {}
    for name, mask in _feature_groups(X.index, data_type).items():
        sf = _SIZE_FACTOR_FUNCS[method](X.loc[mask])
        factors[name] = sf
        values[mask, :] = values[mask, :] / sf.to_numpy()[None, :]
        log.info(f"Sample normalization '{method}' ({name}): size factors range "
                 f"{sf.min():.3g}-{sf.max():.3g}.")
    return pd.DataFrame(values, index=X.index, columns=X.columns), pd.DataFrame(factors)


def _imputation_settings(imputation: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate an ``imputation`` config block and fill in the defaults (non-detects = 2/3 of the
    lowest detected value of their table)."""
    cfg = dict(imputation or {})
    removed = sorted(set(cfg) & _REMOVED_IMPUTATION_KEYS)
    if removed or cfg.get("method") == "minprob":
        raise ValueError(
            f"imputation: MinProb was removed (keys {removed or ['method: minprob']}). Non-detected values are now "
            "set to a fraction of the lowest detected value of their table; use "
            "'imputation: {method: min_fraction}' (optional 'fraction', default 2/3).")
    unknown = sorted(set(cfg) - set(_DEFAULT_IMPUTATION))
    if unknown:
        raise ValueError(f"imputation: unknown keys {unknown}; allowed: {sorted(_DEFAULT_IMPUTATION)}.")
    cfg = {**_DEFAULT_IMPUTATION, **{k: v for k, v in cfg.items() if v is not None}}
    _check_choice(cfg["method"], IMPUTATION_METHODS, "imputation.method")
    fraction = float(cfg["fraction"])
    if not 0 < fraction <= 1:
        raise ValueError(f"imputation.fraction must be in (0, 1], got {fraction}.")
    return {"method": cfg["method"], "fraction": fraction}


def fill_non_detects(normalized: pd.DataFrame, data_type: str, fraction: float = 2 / 3) -> pd.DataFrame:
    """log2 values with every non-detected value set to ``fraction`` x the lowest detected value of its table.

    ``normalized``: sample-normalized values on the linear scale, NaN (or <= 0) where not detected. A
    "table" is one acquisition (mx chromatography/polarity, ``_feature_groups``), which has its own
    detection limit, so each table gets one floor: ``fraction`` x the smallest detected value of any
    feature in it. The floor is the same in every sample and every feature of the table (no randomness).
    Features with no detected value are dropped. Returns log2 values."""
    X = normalized.astype(float)
    X = X.where(X > 0)
    keep = X.notna().any(axis=1)
    if not keep.all():
        log.info(f"{data_type}: dropped {int((~keep).sum())} features with no detected value.")
        X = X.loc[keep]
    values = X.to_numpy(copy=True)
    for name, mask in _feature_groups(X.index, data_type).items():
        block = values[mask, :]
        missing = np.isnan(block)
        if not missing.any():
            continue
        floor = fraction * float(np.nanmin(block))
        block[missing] = floor
        values[mask, :] = block
        log.info(f"{data_type} {name}: {int(missing.sum())} non-detected values ({missing.mean():.1%}) set to "
                 f"{fraction:.3g} x the lowest detected value = {floor:.4g} (log2 {np.log2(floor):.2f}).")
    return pd.DataFrame(np.log2(values), index=X.index, columns=X.columns)


def effective_library_sizes(counts: pd.DataFrame, size_factors: pd.Series) -> pd.Series:
    """Effective library size N_j = size_factor_j x geometric mean of the library sizes (column sums).

    With median-of-ratios size factors this is the composition-corrected library size used by
    edgeR/voom; with ``tic`` it equals the raw library size; with ``none`` it is constant.
    """
    libsize = counts.sum(axis=0).astype(float)
    if (libsize <= 0).any():
        raise ValueError(f"Samples with zero total counts: {list(libsize.index[libsize <= 0])}")
    sf = size_factors.reindex(counts.columns).astype(float)
    out = sf * float(np.exp(np.log(libsize).mean()))
    out.index.name = "sample"
    return out.rename("effective_library_size")


def log2_cpm(counts: pd.DataFrame, effective_library_size: pd.Series) -> pd.DataFrame:
    """voom log2-counts-per-million: ``log2((count + 0.5) / (N_j + 1) * 1e6)``."""
    N = effective_library_size.reindex(counts.columns).to_numpy(dtype=float)
    values = counts.to_numpy(dtype=float)
    return pd.DataFrame(np.log2((values + 0.5) / (N[None, :] + 1.0) * 1e6),
                        index=counts.index, columns=counts.columns)


def _group_sample_medians(
    logm: pd.DataFrame, detected: pd.DataFrame, data_type: str
) -> Dict[str, Tuple[np.ndarray, pd.Series]]:
    """Per normalization group: (feature mask, per-sample median of the detected log values)."""
    det = detected.reindex(index=logm.index, columns=logm.columns).fillna(False).astype(bool)
    return {name: (mask, logm.loc[mask].where(det.loc[mask]).median(axis=0))
            for name, mask in _feature_groups(logm.index, data_type).items()}


def normalize_and_transform(
    data: pd.DataFrame,
    data_type: str,
    input_state: str,
    scale: str,
    normalization_method: str = "auto",
    recenter_samples: bool = False,
    imputation: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Sample normalization, transform to log2 and (mx/px) a floor for non-detected values.

    * tx, linear input: voom log2-CPM, ``log2((count + 0.5) / (N_j + 1) * 1e6)`` with effective
      library size ``N_j = size_factor_j x geometric mean library size`` (raw input; size factors
      from ``normalization_method``). Prenormalized linear tx is not re-normalized (unit size factors).
    * mx/px, linear input: zeros are non-detects; each is set to ``imputation.fraction`` (default 2/3) of
      the lowest detected value of its table (``fill_non_detects``), then values are log2-transformed.
    * input already on a log or feature-scaled scale (prenormalized only) is passed through.

    ``recenter_samples`` (prenormalized input only) aligns per-sample medians of the detected values,
    separately for each mx chromatography/polarity group.

    Returns dict with ``normalized`` (linear, size-factor normalized; mx/px zeros kept as NaN),
    ``detected`` (boolean observed mask), ``log`` (analysis-ready log2 matrix) and
    ``effective_library_size`` (raw tx only, else None).
    """
    if recenter_samples and input_state == "raw":
        raise ValueError(
            f"{data_type}: recenter_samples is only valid for input_state: prenormalized. Raw input is "
            "already sample-normalized by normalization_method; set recenter_samples: false."
        )
    X = data.apply(pd.to_numeric, errors="coerce").astype(float)
    size_factors = pd.Series(1.0, index=X.columns)
    if input_state == "raw":
        normalized, factors = normalize_samples(X, normalization_method, data_type)
        size_factors = factors["all"] if data_type == "tx" else size_factors
    else:
        if normalization_method not in ("auto", "none"):
            log.info("Sample normalization is ignored for prenormalized input.")
        normalized = X

    effective_lib = None
    if scale in ("log", "scaled"):
        detected = normalized.notna()
        logm = normalized
    elif data_type == "tx":
        detected = X > 0
        lib = effective_library_sizes(X, size_factors)
        logm = log2_cpm(X, lib)
        if input_state == "raw":
            effective_lib = lib
            log.info(f"tx: log2-CPM with effective library sizes {lib.min():.4g}-{lib.max():.4g}.")
    else:
        settings = _imputation_settings(imputation)
        missing_form = normalized.where(normalized > 0)
        logm = fill_non_detects(missing_form, data_type, fraction=settings["fraction"])
        normalized = missing_form.loc[logm.index]
        detected = normalized.notna()

    medians = _group_sample_medians(logm, detected, data_type)
    spread = max((float(m.max() - m.min()) for _, m in medians.values() if m.notna().any()), default=0.0)
    if recenter_samples:
        values = logm.to_numpy(dtype=float, copy=True)
        for mask, med in medians.values():
            values[mask, :] -= (med - med.mean()).fillna(0.0).to_numpy()[None, :]
        logm = pd.DataFrame(values, index=logm.index, columns=logm.columns)
        log.info(f"Recentered sample medians of detected values per group {list(medians)} "
                 f"(largest spread was {spread:.2f}).")
    elif input_state == "prenormalized" and spread > 1.0:
        log.warning(f"Per-sample median spread is {spread:.2f} on the log scale; "
                    "consider recenter_samples: true.")
    return {"normalized": normalized, "detected": detected, "log": logm,
            "effective_library_size": effective_lib}


def variance_score(data: pd.DataFrame) -> pd.Series:
    """Log variance minus the median log variance of features with similar mean level."""
    lv = np.log(data.var(axis=1, ddof=1).fillna(0.0).clip(lower=1e-12))
    n_bins = int(min(20, max(1, len(lv) // 50)))
    bins = pd.qcut(data.mean(axis=1).rank(method="first"), n_bins, labels=False)
    return lv - lv.groupby(bins).transform("median")


def _groups_to_samples(columns: pd.Index, sample_to_group: Dict[str, Any]) -> Dict[Any, list]:
    groups: Dict[Any, list] = {}
    for s in columns:
        g = sample_to_group.get(s)
        if g is not None and not pd.isna(g):
            groups.setdefault(g, []).append(s)
    return groups


def replicate_outlier_pvalues(data: pd.DataFrame, sample_to_group: Dict[str, Any],
                              detected: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Per feature, the replicate that departs most from its replicate group and how surprising that is.

    Residuals are taken from each replicate group's mean (``e_j = x_j - mean of j's group``), pooled over
    all groups. The most outlying replicate has the largest internally studentized residual
    ``r_j = e_j / (s * sqrt(1 - 1/m_j))`` (``s^2 = RSS / (n - k)``, ``m_j`` observed members of j's group);
    its externally studentized residual ``t_j = r_j * sqrt((n - k - 1) / (n - k - r_j^2))`` follows Student's
    t on ``n - k - 1`` df, and ``p`` is its two-sided p-value times the number of replicates that have group
    mates (Bonferroni; Cook & Weisberg 1982). With one group this is Grubbs' test (Grubbs 1969).

    ``r_j`` depends only on the direction of the residual vector, not on its length or on the group means,
    so for normal errors the filter is independent of any test of the group means (Bourgon et al. 2010).
    ``detected`` (observed mask, same shape): a group in which no replicate was detected is consistently
    absent and is left out, since its values are a floor (mx/px: 2/3 of the table's lowest detected value;
    tx: set by the library size for zero counts); a non-detected replicate in a group where others were detected stays in, as a disagreement.
    Missing values and samples without a group are left out; a feature with fewer than 2 residual df
    gets ``p = 1``. Returns ``sample`` (the most outlying replicate), ``r2`` and ``p`` per feature.
    """
    X = data.to_numpy(dtype=float)
    labels = pd.Series([sample_to_group.get(c) for c in data.columns], dtype=object)
    codes, uniques = pd.factorize(labels)                     # unlabeled samples get -1
    n, k = X.shape[1], len(uniques)
    M = np.zeros((n, max(k, 1)))
    labeled = np.flatnonzero(codes >= 0)
    M[labeled, codes[labeled]] = 1.0                          # samples x groups
    obs = np.isfinite(X) & (codes >= 0)[None, :]
    if detected is not None:
        det = detected.reindex(index=data.index, columns=data.columns).fillna(1).to_numpy(dtype=float) > 0
        obs &= ((det & obs).astype(float) @ M @ M.T) > 0    # the sample's group has a detected replicate
    Xo = np.where(obs, X, 0.0)
    count = obs.astype(float) @ M                             # features x groups
    means = (Xo @ M) / np.where(count > 0, count, 1.0)
    e = np.where(obs, X - means @ M.T, 0.0)
    m = count @ M.T                                           # observed members of each sample's group
    df = obs.sum(axis=1) - (count > 0).sum(axis=1)
    rss = (e ** 2).sum(axis=1)
    has_mates = obs & (m >= 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        s2 = rss / df
        r2 = np.where(has_mates, e ** 2 / (s2[:, None] * (1.0 - 1.0 / np.where(m > 0, m, 1.0))), 0.0)
        r2 = np.nan_to_num(r2, nan=0.0, posinf=0.0)
        j = r2.argmax(axis=1)
        r2max = r2[np.arange(len(X)), j]
        dfe = df - 1.0
        t2 = np.where(r2max < df, r2max * dfe / (df - r2max), np.inf)
        p = 2.0 * stats.t.sf(np.sqrt(t2), np.maximum(dfe, 1.0)) * has_mates.sum(axis=1)
    p = np.where((dfe >= 1) & (rss > 0), np.minimum(p, 1.0), 1.0)
    return pd.DataFrame({"sample": data.columns[j], "r2": r2max, "p": p}, index=data.index)


def filter_replicate_outliers(data: pd.DataFrame, sample_to_group: Dict[str, Any],
                              alpha: float = DEFAULT_OUTLIER_ALPHA, dataset_name: str = "", *,
                              detected: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Drop features whose replicates disagree: one replicate departs from its replicate group
    (:func:`replicate_outlier_pvalues` ``p < alpha``). Runs on the log scale; about ``alpha`` of
    outlier-free features are removed, whatever the design. Features that are noisy in every replicate
    alike are kept: the tests already weigh them by their spread, and filtering on the spread itself
    would bias the tests. A warning names any sample that is the outlying replicate of a large share of
    the removed features: that points to a problem with the sample (e.g. its normalization), which is
    better fixed for the sample than by removing features."""
    if not 0 < alpha < 1:
        raise ValueError(f"outlier_filter alpha must be in (0, 1), got {alpha}.")
    groups = _groups_to_samples(data.columns, sample_to_group)
    if sum(len(s) for s in groups.values()) - len(groups) < 2:
        log.warning(f"{dataset_name}: too few replicates (fewer than 2 residual degrees of freedom); "
                    "replicate outlier filter has no effect.")
        return data
    res = replicate_outlier_pvalues(data, sample_to_group, detected)
    drop = (res["p"] < alpha).to_numpy()
    out = data.loc[~drop]
    log.info(f"{dataset_name}: outlier filter removed {int(drop.sum())} of {data.shape[0]} features with one "
             f"replicate departing from its replicate group (Grubbs-type test, alpha={alpha:g}; "
             f"{len(groups)} groups, {data.shape[1]} samples).")
    share = res.loc[drop, "sample"].value_counts() / max(int(drop.sum()), 1)
    for sample, frac in share[(share > OUTLIER_SAMPLE_SHARE_WARN) & (drop.sum() >= 20)].items():
        log.warning(f"{dataset_name}: sample '{sample}' is the outlying replicate in {frac:.0%} of the "
                    f"{int(drop.sum())} removed features. A shift of the whole sample (e.g. its size factor or "
                    "library size) removes features that are fine in every other sample: check the sample, and "
                    "consider fixing its normalization or removing it from the link table.")
    return out


def zscore_samples(data: pd.DataFrame, robust: bool = False) -> pd.DataFrame:
    """Per-feature z-score across columns. ``robust`` uses median/MAD with the scale floored at 0.5*SD."""
    X = data.astype(float)
    sd = X.std(axis=1, ddof=1)
    if robust:
        center = X.median(axis=1)
        mad = 1.4826 * X.sub(center, axis=0).abs().median(axis=1)
        denom = pd.concat([mad, 0.5 * sd], axis=1).max(axis=1)
    else:
        center = X.mean(axis=1)
        denom = sd
    out = X.sub(center, axis=0).div(denom.where(denom > 0), axis=0)
    return out.fillna(0.0)


def condition_profiles(
    data: pd.DataFrame, sample_to_group: Dict[str, Any], robust: bool = False
) -> pd.DataFrame:
    """Group medians on the log scale, then per-feature z-scored across conditions.

    Needs at least ``MIN_UNPAIRED_CONDITIONS`` conditions; warns below ``RECOMMENDED_UNPAIRED_CONDITIONS``.
    """
    groups = _groups_to_samples(data.columns, sample_to_group)
    k = len(groups)
    if k < MIN_UNPAIRED_CONDITIONS:
        raise ValueError(
            f"replicate_pairing: unpaired needs at least {MIN_UNPAIRED_CONDITIONS} conditions (link-table "
            f"'group' values); found {k}. Each feature profile is z-scored across the condition medians, "
            "which leaves k - 2 degrees of freedom (k = 2: every feature is +-0.707; k = 3: every profile "
            "lies on one circle), so correlations and groupings of features are meaningless. Use "
            "replicate_pairing: paired if samples are matched across data types, or add conditions."
        )
    if k < RECOMMENDED_UNPAIRED_CONDITIONS:
        log.warning(
            f"replicate_pairing: unpaired with only {k} conditions: each feature profile has {k} values "
            f"({k - 2} degrees of freedom after z-scoring), so strong feature-feature correlations arise by "
            f"chance. At least {RECOMMENDED_UNPAIRED_CONDITIONS} conditions are recommended; interpret "
            "feature groups cautiously."
        )
    profiles = pd.DataFrame({str(g): data[s].median(axis=1) for g, s in sorted(groups.items(), key=lambda kv: str(kv[0]))})
    return zscore_samples(profiles, robust=robust)


def represent(
    data: pd.DataFrame,
    pairing: str,
    sample_to_group: Optional[Dict[str, Any]] = None,
    robust: bool = False,
) -> pd.DataFrame:
    """Per-feature z-scores: across samples (paired) or across condition medians (unpaired)."""
    _check_choice(pairing, PAIRINGS, "replicate_pairing")
    if pairing == "paired":
        return zscore_samples(data, robust=robust)
    if sample_to_group is None:
        raise ValueError("sample_to_group is required for unpaired representation.")
    return condition_profiles(data, sample_to_group, robust=robust)


def select_top_variable(blocks: Dict[str, pd.DataFrame], max_features: int) -> Dict[str, list]:
    """Pick the most variable features (mean-adjusted log variance) per dataset within a shared budget.

    Smaller datasets are served first; unused quota is passed on to larger datasets.
    """
    scores = {name: variance_score(df).sort_values(ascending=False) for name, df in blocks.items()}
    order = sorted(scores, key=lambda n: len(scores[n]))
    remaining = int(max_features)
    chosen: Dict[str, list] = {}
    for i, name in enumerate(order):
        take = min(len(scores[name]), remaining // (len(order) - i))
        chosen[name] = list(scores[name].index[:take])
        remaining -= take
    return chosen


def block_scale(data: pd.DataFrame, prefixes: Tuple[str, ...]) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Weight each dataset block by sqrt(mean_k / k) so every block carries equal total variance."""
    sizes = {p: int(data.index.astype(str).str.startswith(p).sum()) for p in prefixes}
    sizes = {p: k for p, k in sizes.items() if k > 0}
    if not sizes:
        return data, {}
    mean_k = float(np.mean(list(sizes.values())))
    weights = {p: float(np.sqrt(mean_k / k)) for p, k in sizes.items()}
    out = data.copy()
    for p, w in weights.items():
        out.loc[out.index.astype(str).str.startswith(p)] *= w
    return out, weights


def run_filter(data: pd.DataFrame, input_state: str, params: Dict[str, Any], dataset_name: str = "") -> pd.DataFrame:
    p = params.get("filtering", {}) or {}
    log.info(f"Running filter stage for dataset: {dataset_name} with input state: {input_state}")
    log.info(f"Starting dataset: {data.shape[0]} features and {data.shape[1]} samples")
    filtered_data = filter_features(
        data, input_state,
        presence_min_percent=p.get("presence_min_percent"),
        magnitude_min_mean=p.get("magnitude_min_mean"),
        dataset_name=dataset_name,
    )
    log.info(f"Filtered dataset: {filtered_data.shape[0]} features and {filtered_data.shape[1]} samples")
    return filtered_data


def run_normalize(
    data: pd.DataFrame, data_type: str, input_state: str, scale: str, params: Dict[str, Any]
) -> Dict[str, Any]:
    return normalize_and_transform(
        data, data_type, input_state, scale,
        normalization_method=params.get("normalization_method", "auto"),
        recenter_samples=bool(params.get("recenter_samples", False)),
        imputation=params.get("imputation"),
    )


def run_outlier_filter(data: pd.DataFrame, params: Dict[str, Any], sample_to_group: Dict[str, Any],
                       dataset_name: str = "", *, detected: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    step = params.get("outlier_filter", {}) or {}
    method = step.get("method", "none")
    if method in (None, "none"):
        return data
    _check_choice(method, OUTLIER_FILTER_METHODS, "outlier_filter.method")
    p = step.get("params", {}) or {}
    log.info(f"Running outlier filter stage for dataset: {dataset_name}")
    log.info(f"Starting dataset: {data.shape[0]} features and {data.shape[1]} samples")
    outlier_filtered_data = filter_replicate_outliers(
        data, sample_to_group,
        alpha=float(p.get("alpha", DEFAULT_OUTLIER_ALPHA)),
        dataset_name=dataset_name, detected=detected,
    )
    log.info(f"Outlier filtered dataset: {outlier_filtered_data.shape[0]} features and {outlier_filtered_data.shape[1]} samples")
    return outlier_filtered_data


def preprocess_dataset(
    data: pd.DataFrame,
    data_type: str,
    input_state: str,
    params: Dict[str, Any],
    sample_to_group: Dict[str, Any],
    dataset_name: str = "",
) -> Dict[str, Any]:
    """Run the per-dataset stages (filter, normalize, outlier_filter) and return every intermediate
    matrix plus the input report. Only the outlier filter reads the replicate groups, and only through
    the residuals from the group means, which the tests of the group means do not depend on."""
    report = inspect_input(data, data_type, input_state)
    scale = report["detected_scale"]
    filtered = run_filter(data, input_state, params, dataset_name)
    result = run_normalize(filtered, data_type, input_state, scale, params)
    outlier_filtered = run_outlier_filter(result["log"], params, sample_to_group, dataset_name,
                                          detected=result["detected"])
    return {
        "report": report,
        "filtered": filtered,
        "normalized": result["normalized"],
        "detected": result["detected"],
        "log": result["log"],
        "effective_library_size": result["effective_library_size"],
        "outlier_filtered": outlier_filtered,
    }
