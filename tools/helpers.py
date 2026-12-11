from __future__ import annotations

# --- Standard library imports ---
import glob
import io
import os
import re
import random
import time
import shutil
import sys
from pathlib import Path
from urllib.parse import unquote
from tqdm.auto import tqdm
import logging
import json
import requests
from functools import reduce, lru_cache
from dataclasses import dataclass

# --- Display and plotting ---
from IPython.display import display

# --- Typing ---
from typing import List, Tuple, Union, Optional, Dict, Any, Callable

# --- Scientific computing & data analysis ---
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import GraphicalLasso

# --- Plotting ---
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import to_hex
from matplotlib import cm
import plotly.graph_objects as go

# --- Network analysis ---
import networkx as nx
import community as community_louvain
import igraph as ig
import leidenalg

# --- Parallelization ---
from joblib import Parallel, delayed

# --- Pure preprocessing functions ---
import tools.preprocessing as prep
from tools.explorer_bundle.network import strongest_edges
from tools.explorer_bundle.structure import deep_recursion

# ====================================
# Helper functions for various tasks
# ====================================

log = logging.getLogger(__name__)
if not log.handlers:
    handler = logging.StreamHandler(sys.stdout)
    fmt = "\033[47m%(levelname)s - %(message)s\033[0m"
    handler.setFormatter(logging.Formatter(fmt))
    log.addHandler(handler)
    log.setLevel(logging.INFO)

def clear_directory(dir_path: str) -> None:
    # Wipe out all contents of dir_path if generating new outputs
    if os.path.exists(dir_path):
        #log.info(f"Clearing existing contents of directory: {dir_path}")
        for filename in os.listdir(dir_path):
            file_path = os.path.join(dir_path, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                log.info(f'Failed to delete {file_path}. Reason: {e}')  

def write_integration_file(
    data: pd.DataFrame,
    output_dir: str,
    filename: str,
    indexing: bool = True,
    index_label: str = None
) -> None:
    """
    Write a DataFrame to a CSV file in the specified output directory.

    Args:
        data (pd.DataFrame): Data to write.
        output_dir (str): Output directory.
        filename (str): Output filename (without extension).
        indexing (bool): Whether to write the index.
        index_label (str, optional): Name for the index column.

    Returns:
        None
    """

    if output_dir:
        if ".csv" in filename:
            filename = filename.replace(".csv", "")
        fname = f"{output_dir}/{filename}.csv"
        if index_label is not None:
            data.index.name = index_label
        data.to_csv(fname, index=indexing)
        log.info(f"\tData saved to {fname}")
    else:
        log.info("Not saving data to disk.")

# ====================================
# Analysis step functions
# ====================================

def variance_selection(
    data: pd.DataFrame,
    max_features: int = 5000,
) -> pd.DataFrame:
    """
    Select the top ``max_features`` most variable features by row-wise variance.

    Parameters
    ----------
    data : pd.DataFrame
        Feature-by-sample (or feature-by-condition) matrix.
    max_features : int
        Number of top-variance features to retain.

    Returns
    -------
    pd.DataFrame
        Subset of ``data`` containing only the top-variance features.
    """
    var_series = data.var(axis=1).sort_values(ascending=False)
    top_idx = var_series.index[:max_features]
    log.info(f"Variance selection: keeping top {max_features} most variable features.")
    return data.loc[top_idx]


def feature_list_selection(
    data: pd.DataFrame,
    feature_list_file: Union[str, Path],
    max_features: int = 10000,
) -> pd.DataFrame:
    """
    Subset features by a user-provided list (one feature name per line).

    Parameters
    ----------
    data : pd.DataFrame
        Feature-by-sample (or feature-by-condition) matrix.
    feature_list_file : str or Path
        Path to a plain-text file with one feature ID per line.
    max_features : int
        Hard cap on the number of features returned.

    Returns
    -------
    pd.DataFrame
        Subset of ``data`` restricted to features in the list (up to ``max_features``).
    """
    path = Path(feature_list_file)
    if not path.is_file():
        raise ValueError(f"Feature list file not found: {path}")
    feature_list = pd.read_csv(path, header=None, sep=r"\s+", engine="python")[0].astype(str).tolist()
    intersect = list(set(data.index).intersection(feature_list))
    if not intersect:
        log.warning("No features from the list were present in the data matrix.")
        return pd.DataFrame()
    ordered = [f for f in feature_list if f in intersect][:max_features]
    log.info(f"Feature list selection: {len(ordered)} features retained from {feature_list_file}.")
    return data.loc[ordered]


def perform_feature_selection(
    data: pd.DataFrame,
    metadata: pd.DataFrame,
    config: Dict[str, Any],
    output_dir: str = None,
    output_filename: str = None,
    datasets: List = None,
) -> pd.DataFrame:
    """
    Apply feature selection to the integrated matrix.

    Supported methods (set ``analysis.feature_selection.method`` in ``analysis.yml``):

    * ``"variance"``     — keep the most variable features. When ``datasets`` is given, each
      dataset's mean-adjusted log-scale variance (from ``outlier_filtered_data``) is ranked
      separately within a shared ``params.max_features`` budget; the z-scored integrated matrix
      itself has uniform variance and cannot be ranked. Selected blocks are then weighted so every
      dataset carries equal total variance (disable with ``params.block_scale: false``).
    * ``"feature_list"`` — keep only features present in a user-supplied text file (at most
      ``params.max_features``).

    ``params.max_features`` (default 5000) is the single feature budget for both methods.

    Parameters
    ----------
    data : pd.DataFrame
        Integrated feature matrix (features x samples or features x conditions).
    metadata : pd.DataFrame
        Integrated metadata (not used for selection, kept for API consistency).
    config : dict
        The ``feature_selection`` sub-dict from ``analysis.yml``.
    output_dir : str
        Directory to write the selected feature matrix.
    output_filename : str
        Output CSV filename (without extension).

    Returns
    -------
    pd.DataFrame
        Subset of ``data`` after feature selection.
    """
    method = config.get("method")
    if method is None:
        log.info("No feature_selection method specified — returning all features.")
        return data
    method = method.lower().strip()

    params_block = config.get("params") or {}
    max_features = int(params_block.get("max_features", 5000))
    if max_features < 1:
        raise ValueError(f"feature_selection.params.max_features must be a positive integer, got {max_features}.")

    valid_methods = {"variance", "feature_list"}
    if method not in valid_methods:
        raise ValueError(
            f"Unsupported feature-selection method '{method}'. "
            f"Valid options: {sorted(valid_methods)}"
        )

    log.info(f"Performing feature selection using method '{method}'.")

    if method == "variance":
        if datasets:
            blocks = {}
            for ds in datasets:
                df = ds.outlier_filtered_data.copy()
                if not df.index.astype(str).str.startswith(f"{ds.dataset_name}_").all():
                    df.index = [f"{ds.dataset_name}_{i}" for i in df.index]
                blocks[ds.dataset_name] = df.loc[df.index.isin(data.index)]
            chosen = prep.select_top_variable(blocks, max_features)
            selected = [f for feats in chosen.values() for f in feats]
            subset = data.loc[selected]
            if params_block.get("block_scale", True):
                subset, weights = prep.block_scale(subset, tuple(f"{ds.dataset_name}_" for ds in datasets))
                log.info(f"Block weights applied per dataset: {weights}")
        else:
            subset = variance_selection(data, max_features=max_features)
    else:  # feature_list
        feature_list_file = params_block.get("feature_list_file")
        if not feature_list_file:
            raise ValueError(
                "feature_selection.params.feature_list_file must be set when method='feature_list'."
            )
        subset = feature_list_selection(data, feature_list_file=feature_list_file, max_features=max_features)

    if subset.empty:
        raise ValueError(
            f"Feature selection (method='{method}') returned an empty matrix. "
            "Adjust your parameters."
        )

    log.info(f"Feature selection complete: {subset.shape[0]} features retained out of {data.shape[0]}.")
    write_integration_file(subset, output_dir, output_filename, indexing=True)
    return subset

def _block_pair(
    Z_i: np.ndarray,
    Z_j: np.ndarray,
    idx_i: np.ndarray,
    idx_j: np.ndarray,
    scale: float,
    cutoff: float,
    keep_negative: bool,
) -> List[Tuple[int, int, float]]:
    """
    Z_i : (n_samples, b_i)   - transcript block
    Z_j : (n_samples, b_j)   - metabolite block
    idx_i / idx_j : global column indices of the two blocks (int arrays)
    scale : factor to turn the raw dot-product into the final similarity
    """
    # dot-product (fast BLAS)
    sim = (Z_i.T @ Z_j) * scale                # shape (b_i, b_j)

    if keep_negative:
        mask = np.abs(sim) >= cutoff
    else:
        mask = sim >= cutoff

    ii, jj = np.where(mask)                    # indices *inside* the block
    return [
        (int(idx_i[ii[k]]), int(idx_j[jj[k]]), float(sim[ii[k], jj[k]]))
        for k in range(ii.size)
    ]

def calculate_correlated_features(
    data: pd.DataFrame,
    output_filename: str,
    output_dir: str,
    feature_prefixes: List[str] = None,
    method: str = "pearson",
    cutoff: float = 0.75,
    keep_negative: bool = False,
    block_size: int = 500,
    n_jobs: int = 1,
    corr_mode: str = "full",
) -> pd.DataFrame:
    """
    Compute feature correlation on an already normalised feature-by-sample matrix.

    Parameters
    ------
    data : pd.DataFrame
        Rows = features, columns = samples.
        Must already be log-scaled / z-scored etc.
    feature_prefixes : list of str, optional
        List of feature prefixes to distinguish datatypes.
        If None, defaults to ["tx_", "mx_"].
        Example: ["tx_", "mx_", "px_"]
    method : str, default 'pearson'
        Similarity to compute - ``'pearson'``, ``'spearman'``,
        ``'cosine'``, ``'centered_cosine'``, ``'bicor'``,
        ``'dcor'``, or ``'sparse_partial'``.
    cutoff : float, default 0.75
        Minimum absolute similarity (or minimum similarity if
        ``keep_negative=False``) for a pair to be kept.
    keep_negative : bool, default False
        If True, also keep negative correlations whose absolute value
        exceeds ``cutoff``.
    block_size : int, default 500
        Number of features processed per block.
    n_jobs : int, default 1
        Parallelism over transcript blocks.  ``-1`` uses all cores.
    corr_mode : str, default "full"
        Correlation mode:
        - "full": Compute all pairwise correlations (within and between datatypes)
        - "bipartite": Only compute correlations between different datatypes
        - Any other string: Should match a feature prefix

    Returns
    ---
    pd.DataFrame
        Columns ``['feature_1', 'feature_2', 'correlation']``.
    """

    log.info("Starting feature correlation computation...")
    
    # Validate method
    valid_methods = {"pearson", "spearman", "cosine", "centered_cosine", "bicor", "dcor", "sparse_partial"}
    if method not in valid_methods:
        raise ValueError(f"Unsupported method '{method}'. Valid: {valid_methods}")
    
    if method in ["dcor"]:
        log.info(f"Using advanced correlation method: {method}")
        return _calculate_dcor_correlation(
            data=data,
            output_filename=output_filename,
            output_dir=output_dir,
            feature_prefixes=feature_prefixes,
            method=method,
            cutoff=cutoff,
            keep_negative=keep_negative,
            corr_mode=corr_mode,
        )

    if method == "sparse_partial":
        return _calculate_sparse_partial_correlations(
            data=data,
            feature_prefixes=feature_prefixes,
            alpha=0.01,
            cutoff=cutoff,
            corr_mode=corr_mode,
            max_iter=500
        )
    
    # Create feature type designation based on prefixes
    ftype = pd.Series(index=data.index, dtype=object)
    ftype[:] = None  # Initialize with None
    
    for i, prefix in enumerate(feature_prefixes):
        mask = data.index.str.startswith(prefix)
        ftype[mask] = f"datatype_{i}"  # Generic datatype labels
    
    if ftype.isnull().any():
        invalid = ftype[ftype.isnull()].index.tolist()
        log.info(f"Invalid feature names detected: {invalid}")
        raise ValueError(f"Feature names must start with one of {feature_prefixes}. Invalid: {invalid}")

    # Basic checks
    if not isinstance(ftype, pd.Series):
        raise TypeError("feature_type must be a pandas Series.")
    if not ftype.index.equals(data.index):
        raise ValueError("Index of feature_type must match data rows.")
    if method not in {
        "pearson", "spearman", "cosine", "centered_cosine", "bicor"
    }:
        raise ValueError(f"Unsupported method '{method}'.")

    log.info(f"Using method: {method}, cutoff: {cutoff}, keep_negative: {keep_negative}, block_size: {block_size}, n_jobs: {n_jobs}, corr_mode: {corr_mode}")

    # Identify feature indices for each datatype
    X = data.T.values.astype(np.float64, copy=False)   # (n_samples, n_features)
    feature_names = data.index.to_numpy()
    n_features = X.shape[1]

    # Create indices for each datatype
    datatype_indices = {}
    for i, prefix in enumerate(feature_prefixes):
        datatype_name = f"datatype_{i}"
        mask = ftype.eq(datatype_name).values
        datatype_indices[datatype_name] = np.where(mask)[0]
        log.info(f"Found {len(datatype_indices[datatype_name])} features with prefix '{prefix}'.")

    # Determine which pairs to compute based on corr_mode
    if corr_mode == "bipartite":
        # Only compute between different datatypes
        pairs = []
        datatypes = list(datatype_indices.keys())
        for i, dtype1 in enumerate(datatypes):
            for dtype2 in datatypes[i+1:]:  # Only unique pairs
                pairs.append((datatype_indices[dtype1], datatype_indices[dtype2]))
                pairs.append((datatype_indices[dtype2], datatype_indices[dtype1]))  # Both directions
        log.info(f"Computing bipartite correlations between {len(pairs)//2} datatype pairs.")
    elif corr_mode == "full":
        # All pairs (including within group)
        all_idx = np.arange(n_features)
        pairs = [(all_idx, all_idx)]
        log.info("Computing all pairwise correlations (including within datatype).")
    else:
        # Check if corr_mode matches a feature prefix
        matching_prefix = None
        for prefix in feature_prefixes:
            if corr_mode == prefix.rstrip('_'):  # Allow both "tx" and "tx_"
                matching_prefix = prefix
                break
        
        # Also check if corr_mode exactly matches any feature prefix including underscore
        if matching_prefix is None:
            for prefix in feature_prefixes:
                if corr_mode == prefix:
                    matching_prefix = prefix
                    break
        
        # Check if any features start with the corr_mode string
        if matching_prefix is None:
            feature_first_parts = [feature.split('_')[0] + '_' for feature in data.index]
            if any(corr_mode + '_' == part for part in feature_first_parts):
                matching_prefix = corr_mode + '_'
            elif any(corr_mode == part.rstrip('_') for part in feature_first_parts):
                matching_prefix = corr_mode + '_'
        
        if matching_prefix is None:
            raise ValueError(f"corr_mode '{corr_mode}' does not match 'bipartite', 'full', or any feature prefix from {feature_prefixes}")
        
        # Find the datatype index for the matching prefix
        target_datatype = None
        for i, prefix in enumerate(feature_prefixes):
            if prefix == matching_prefix or prefix.rstrip('_') == corr_mode:
                target_datatype = f"datatype_{i}"
                break
        
        if target_datatype is None or target_datatype not in datatype_indices:
            raise ValueError(f"No features found with prefix matching '{corr_mode}'")
        
        # Only compute correlations within this datatype
        target_indices = datatype_indices[target_datatype]
        pairs = [(target_indices, target_indices)]
        log.info(f"Computing intra-datatype correlations for prefix '{matching_prefix}' ({len(target_indices)} features).")

    # Transform data once according to the requested similarity
    log.info("Transforming data matrix for correlation computation...")
    Z, scale = _set_up_matrix(X, method)
    log.info("Data transformation complete.")

    # Block-wise computation
    def _process_block(i_idx, j_idx, t_start: int, t_end: int) -> List[Tuple[int, int, float]]:
        block_i_idx = i_idx[t_start:t_end]
        Z_i = Z[:, block_i_idx]
        block_results: List[Tuple[int, int, float]] = []
        for m_start in range(0, len(j_idx), block_size):
            m_end = min(m_start + block_size, len(j_idx))
            block_j_idx = j_idx[m_start:m_end]
            Z_j = Z[:, block_j_idx]
            block_results.extend(
                _block_pair(
                    Z_i,
                    Z_j,
                    block_i_idx,
                    block_j_idx,
                    scale,
                    cutoff,
                    keep_negative,
                )
            )
        #log.info(f"Processed block {t_start}:{t_end} against target features.")
        return block_results

    # Parallel over blocks
    all_pairs: List[Tuple[int, int, float]] = []
    for i_idx, j_idx in pairs:
        log.info(f"Processing {len(i_idx)} source features in blocks of {block_size}...")
        block_ranges = list(range(0, len(i_idx), block_size))
        if n_jobs == 1:
            for t_start in block_ranges:
                t_end = min(t_start + block_size, len(i_idx))
                all_pairs.extend(_process_block(i_idx, j_idx, t_start, t_end))
        else:
            n_jobs_eff = -1 if n_jobs == -1 else n_jobs
            log.info(f"Processing in parallel with {n_jobs_eff} jobs...")
            parallel = Parallel(n_jobs=n_jobs_eff, backend="loky", verbose=0)
            chunks = parallel(
                delayed(_process_block)(i_idx, j_idx, t_start, min(t_start + block_size, len(i_idx)))
                for t_start in block_ranges
            )
            log.info("Parallel block processing complete.")
            all_pairs.extend([pair for sublist in chunks for pair in sublist])

    if not all_pairs:
        empty_df = pd.DataFrame(columns=["feature_1", "feature_2", "correlation"])
        log.info("Warning: No pairs passed the correlation cutoff. Returning empty DataFrame.")
        write_integration_file(data=empty_df, output_dir=output_dir, filename=output_filename, indexing=True)
        return empty_df

    log.info(f"Total pairs passing cutoff: {len(all_pairs)}")
    tr_idx, met_idx, sims = zip(*all_pairs)
    df = pd.DataFrame(
        {
            "feature_1": feature_names[np.fromiter(tr_idx, dtype=int, count=len(tr_idx))],
            "feature_2": feature_names[np.fromiter(met_idx, dtype=int, count=len(met_idx))],
            "correlation": sims,
        }
    )
    
    df["abs_corr"] = np.abs(df["correlation"])
    df = df.sort_values("abs_corr", ascending=False).drop(columns="abs_corr")

    log.info(f"Writing correlation results to {output_dir}/{output_filename}.csv")
    write_integration_file(data=df, output_dir=output_dir, filename=output_filename, indexing=True)
    log.info("Correlation computation complete.")
    return df

def _set_up_matrix(
    X: np.ndarray,
    method: str,
    data_is_normalized: bool = False,
) -> Tuple[np.ndarray, float]:
    """
    Parameters
    ------
    X : (n_samples, n_features) ndarray
        Data matrix (already log2-scaled and z-scored).
    method : str
        One of  {'pearson', 'spearman', 'cosine',
                  'centered_cosine', 'bicor'}.
    data_is_normalized : bool, default False
        If True, assumes X is already log2-scaled and z-scored.
        For Pearson correlation, will still re-normalize after centering.

    Returns
    -------
    Z : ndarray, same shape as X
        Transformed matrix.
    scale : float
        Multiplicative factor that must be applied to the dot-product
        `Z_i.T @ Z_j` to obtain the final similarity.
        For Pearson / Spearman   → 1/(n_samples-1)
        For Bicor / Cosine / Centered-Cosine   → 1
    """
    n = X.shape[0]

    if method == "bicor":
        # Biweight midcorrelation: median/MAD-based weights, then unit-norm columns
        med = np.median(X, axis=0, keepdims=True)
        dev = X - med
        mad = np.median(np.abs(dev), axis=0, keepdims=True)
        mad[mad == 0] = np.inf  # constant feature -> zero vector
        u = dev / (9.0 * mad)
        w = (1.0 - u ** 2) ** 2 * (np.abs(u) < 1.0)
        Xt = dev * w
        norm = np.linalg.norm(Xt, axis=0, keepdims=True)
        norm[norm == 0] = 1.0
        return Xt / norm, 1.0

    if method == "spearman":
        X = rankdata(X, axis=0)

    if method in ["pearson", "spearman"]:
        # Even if data is already z-scored, we need to:
        # 1. Center (mean = 0)
        # 2. Normalize by std (std = 1)
        # This ensures proper correlation calculation
        
        # Center the data
        mu = X.mean(axis=0, keepdims=True)
        Z = X - mu
        
        # Normalize by standard deviation
        # Use ddof=1 for sample standard deviation
        std = Z.std(axis=0, keepdims=True, ddof=1)
        
        # Avoid division by zero for constant features
        std[std == 0] = 1.0
        
        # Normalize
        Z = Z / std
        
        # Scale factor for correlation
        scale = 1.0 / (n - 1)
        
    elif method == "cosine":
        # Normalize to unit length (L2 norm)
        norm = np.linalg.norm(X, axis=0, keepdims=True)
        norm[norm == 0] = 1.0
        Z = X / norm
        scale = 1.0
        
    elif method == "centered_cosine":
        # Center then normalize to unit length
        mu = X.mean(axis=0, keepdims=True)
        Xc = X - mu
        norm = np.linalg.norm(Xc, axis=0, keepdims=True)
        norm[norm == 0] = 1.0
        Z = Xc / norm
        scale = 1.0
        
    else:
        raise ValueError(
            f"Method '{method}' not recognised. Choose "
            "'pearson', 'spearman', 'cosine', 'centered_cosine' or 'bicor'."
        )
    
    return Z, scale

def _calculate_sparse_partial_correlations(
    data: pd.DataFrame,
    feature_prefixes: List[str],
    alpha: float = 0.1, #higher for larger datasets?
    cutoff: float = 0.3,
    corr_mode: str = "full",
    max_iter: int = 100
) -> pd.DataFrame:
    """
    Fast non-bivariate correlation using Graphical Lasso.
        
    Args:
        data: Feature matrix (features x samples)
        alpha: Sparsity parameter (0.001-0.1 typical range)
               Lower = denser network, slower computation
        cutoff: Minimum absolute partial correlation to keep
        max_iter: Maximum iterations (lower = faster but less accurate)
    """
    
    # Subset features based on mode
    if corr_mode == "full":
        features = data.index.tolist()
    elif corr_mode == "bipartite":
        features = data.index.tolist()
    else:
        features = [f for f in data.index if f.startswith(f"{corr_mode}_")]
    
    log.info(f"Computing sparse partial correlations for {len(features)} features...")
    
    # Prepare data (samples x features for sklearn)
    X = data.loc[features].T.fillna(0).values
    
    # Standardize features (important for GraphicalLasso)
    X = StandardScaler().fit_transform(X)
    
    log.info(f"  Fitting Graphical Lasso (alpha={alpha}, max_iter={max_iter})...")
    
    # Fit model with fixed alpha (no cross-validation = much faster)
    model = GraphicalLasso(
        alpha=alpha,
        max_iter=max_iter,
        tol=1e-3,  # Slightly relaxed tolerance for speed
        verbose=1,  # Show progress
        assume_centered=False
    )
    
    model.fit(X)
    
    log.info(f"  Converged in {model.n_iter_} iterations")
    
    # Convert precision matrix to partial correlations
    precision = model.precision_
    
    # Partial correlation formula: 
    # ρ_ij = -precision[i,j] / sqrt(precision[i,i] * precision[j,j])
    diag = np.sqrt(np.diag(precision))
    partial_corr = -precision / np.outer(diag, diag)
    np.fill_diagonal(partial_corr, 0)  # Remove self-correlations
    
    # Extract edges above cutoff
    log.info(f"  Extracting edges above cutoff {cutoff}...")
    correlation_data = []
    feature_names = data.loc[features].index.tolist()
    
    # Only upper triangle to avoid duplicates
    rows, cols = np.triu_indices_from(partial_corr, k=1)
    
    for i, j in zip(rows, cols):
        corr_val = partial_corr[i, j]
        if abs(corr_val) >= cutoff:
            correlation_data.append({
                'feature_1': feature_names[i],
                'feature_2': feature_names[j],
                'correlation': corr_val
            })
    
    results_df = pd.DataFrame(correlation_data)
    log.info(f"  Found {len(results_df):,} correlations above cutoff")
    
    return results_df

def _calculate_dcor_correlation(
    data: pd.DataFrame,
    output_filename: str,
    output_dir: str,
    feature_prefixes: List[str],
    method: str,
    cutoff: float,
    keep_negative: bool,
    corr_mode: str,
) -> pd.DataFrame:
    """
    Calculate correlations using advanced methods (dcor).
    
    These methods don't benefit from the block-wise optimization used for
    standard correlations, so we compute them directly.
    """
    
    log.info(f"Computing {method} correlations for {data.shape[0]} features...")
    
    # Create feature type designation
    ftype = pd.Series(index=data.index, dtype=object)
    ftype[:] = None
    
    for i, prefix in enumerate(feature_prefixes):
        mask = data.index.str.startswith(prefix)
        ftype[mask] = f"datatype_{i}"
    
    if ftype.isnull().any():
        invalid = ftype[ftype.isnull()].index.tolist()
        raise ValueError(f"Feature names must start with one of {feature_prefixes}. Invalid: {invalid}")
    
    # Identify feature indices for each datatype
    X = data.T.values.astype(np.float64, copy=False)
    feature_names = data.index.to_numpy()
    n_features = X.shape[1]
    
    datatype_indices = {}
    for i, prefix in enumerate(feature_prefixes):
        datatype_name = f"datatype_{i}"
        mask = ftype.eq(datatype_name).values
        datatype_indices[datatype_name] = np.where(mask)[0]
        log.info(f"Found {len(datatype_indices[datatype_name])} features with prefix '{prefix}'.")
    
    # Determine which pairs to compute
    if corr_mode == "bipartite":
        pairs = []
        datatypes = list(datatype_indices.keys())
        for i, dtype1 in enumerate(datatypes):
            for dtype2 in datatypes[i+1:]:
                pairs.append((datatype_indices[dtype1], datatype_indices[dtype2]))
    elif corr_mode == "full":
        all_idx = np.arange(n_features)
        pairs = [(all_idx, all_idx)]
    else:
        # Find matching datatype
        matching_prefix = None
        for prefix in feature_prefixes:
            if corr_mode == prefix.rstrip('_') or corr_mode == prefix:
                matching_prefix = prefix
                break
        
        if matching_prefix is None:
            raise ValueError(f"corr_mode '{corr_mode}' does not match any feature prefix")
        
        target_datatype = None
        for i, prefix in enumerate(feature_prefixes):
            if prefix == matching_prefix or prefix.rstrip('_') == corr_mode:
                target_datatype = f"datatype_{i}"
                break
        
        if target_datatype not in datatype_indices:
            raise ValueError(f"No features found with prefix matching '{corr_mode}'")
        
        target_indices = datatype_indices[target_datatype]
        pairs = [(target_indices, target_indices)]
    
    # Compute correlations based on method
    all_results = []
    
    for i_idx, j_idx in pairs:
        if method == "dcor":
            results = _compute_distance_correlation(X, i_idx, j_idx, cutoff, keep_negative)
        
        all_results.extend(results)
    
    if not all_results:
        empty_df = pd.DataFrame(columns=["feature_1", "feature_2", "correlation"])
        log.info("Warning: No pairs passed the correlation cutoff.")
        write_integration_file(data=empty_df, output_dir=output_dir, filename=output_filename, indexing=True)
        return empty_df
    
    # Convert to DataFrame
    log.info(f"Total pairs passing cutoff: {len(all_results)}")
    tr_idx, met_idx, sims = zip(*all_results)
    df = pd.DataFrame({
        "feature_1": feature_names[np.array(tr_idx)],
        "feature_2": feature_names[np.array(met_idx)],
        "correlation": sims,
    })
    df["abs_corr"] = np.abs(df["correlation"])
    df = df.sort_values("abs_corr", ascending=False).drop(columns="abs_corr")
    
    write_integration_file(data=df, output_dir=output_dir, filename=output_filename, indexing=True)
    log.info("Correlation computation complete.")
    return df

def _compute_distance_correlation(
    X: np.ndarray,
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    cutoff: float,
    keep_negative: bool,
) -> List[Tuple[int, int, float]]:
    """
    Compute distance correlation between features using precomputed distance 
    matrices AND parallel processing for maximum performance.
    
    This approach:
    1. Precomputes distance matrices for i_idx features once
    2. Processes j features in parallel for each i feature
    3. Uses the fast manual distance correlation calculation
    
    Args:
        X: Data matrix (n_samples, n_features)
        i_idx: Indices of source features
        j_idx: Indices of target features
        cutoff: Minimum correlation threshold
        keep_negative: Whether to keep negative correlations (ignored for dcor)
        
    Returns:
        List of (i_index, j_index, correlation) tuples passing the cutoff
    """
    
    log.info("  Precomputing distance matrices for source features...")
    distance_matrices_i = {}
    for i in tqdm(i_idx, desc="Precomputing distances", unit="feature"):
        x_i = X[:, i]
        distances = np.abs(x_i[:, np.newaxis] - x_i[np.newaxis, :])
        distance_matrices_i[i] = distances
    
    log.info("  Computing distance correlations in parallel...")
    
    def process_i_feature(i):
        """Process all j features for a single i feature in parallel."""
        dist_i = distance_matrices_i[i]
        feature_results = []
        
        for j in j_idx:
            if i == j:
                continue
            
            x_j = X[:, j]
            dist_j = np.abs(x_j[:, np.newaxis] - x_j[np.newaxis, :])
            
            # Use fast manual computation
            dc = _fast_distance_correlation(dist_i, dist_j)
            
            # Distance correlation is always >= 0
            if dc >= cutoff:
                feature_results.append((int(i), int(j), float(dc)))
        
        return feature_results
    
    # Parallel processing over i features
    all_results = Parallel(n_jobs=-1, backend="loky")(
        delayed(process_i_feature)(i)
        for i in tqdm(i_idx, desc="Distance correlation", unit="feature")
    )
    
    # Flatten the nested results
    results = [pair for feature_results in all_results for pair in feature_results]
    
    log.info(f"  Found {len(results)} correlations passing cutoff")
    
    return results

def _fast_distance_correlation(dist_A: np.ndarray, dist_B: np.ndarray) -> float:
    """
    Fast computation of distance correlation from precomputed distance matrices.
    
    This implements the distance correlation formula directly to avoid
    overhead from the dcor library's repeated calculations.
    """
    n = dist_A.shape[0]
    
    # Double center the distance matrices
    # This is the key operation in distance correlation
    row_mean_A = dist_A.mean(axis=1, keepdims=True)
    col_mean_A = dist_A.mean(axis=0, keepdims=True)
    grand_mean_A = dist_A.mean()
    A_centered = dist_A - row_mean_A - col_mean_A + grand_mean_A
    
    row_mean_B = dist_B.mean(axis=1, keepdims=True)
    col_mean_B = dist_B.mean(axis=0, keepdims=True)
    grand_mean_B = dist_B.mean()
    B_centered = dist_B - row_mean_B - col_mean_B + grand_mean_B
    
    # Compute distance covariance and variances
    dcov_AB = np.sqrt(np.sum(A_centered * B_centered) / (n * n))
    dvar_A = np.sqrt(np.sum(A_centered * A_centered) / (n * n))
    dvar_B = np.sqrt(np.sum(B_centered * B_centered) / (n * n))
    
    # Distance correlation
    if dvar_A > 0 and dvar_B > 0:
        return dcov_AB / np.sqrt(dvar_A * dvar_B)
    else:
        return 0.0

def _make_prefix_maps(prefixes: List[str]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Return two dicts:
        prefix → color (hex)
        prefix → shape (networkx-compatible string)
    colors are taken from a viridis palette and are reproducible.
    """
    palette = cm.viridis(np.linspace(0, 1, max(3, len(prefixes))))
    colors = [to_hex(c) for c in palette]
    shape_map = {}
    for i, pref in enumerate(prefixes):
        shape_map[pref] = "circle" if i == 0 else "diamond"
    color_map = {pref: colors[i % len(colors)] for i, pref in enumerate(prefixes)}
    return color_map, shape_map

def _build_sparse_adj(
    corr_df: pd.DataFrame,
    prefixes: List[str],
) -> sp.coo_matrix:
    """
    Returns a COO-format sparse matrix where the data are the *edge weights*.

    Includes all non-zero correlations from corr_df (diagonal excluded).
    """
    # Ensure NaNs become zeros
    corr_vals = corr_df.fillna(0.0).values

    # Keep all non-zero entries (the correlation caller already applied any cutoff)
    mask = corr_vals != 0.0
    np.fill_diagonal(mask, False)

    # Extract sparse representation
    row_idx, col_idx = np.where(mask)
    weights = corr_vals[row_idx, col_idx]
    n = corr_df.shape[0]

    return sp.coo_matrix((weights, (row_idx, col_idx)), shape=(n, n))

def _graph_from_sparse(
    adj: sp.coo_matrix,
    node_names: np.ndarray,
) -> nx.Graph:
    """
    Convert a COO adjacency matrix to a networkx Graph with the original
    node names as labels.
    """
    G = nx.from_scipy_sparse_array(adj, edge_attribute="weight", create_using=nx.Graph())
    mapping = dict(enumerate(node_names))
    return nx.relabel_nodes(G, mapping)

def _assign_node_attributes(
    G: nx.Graph,
    prefixes: List[str],
    color_map: Dict[str, str],
    shape_map: Dict[str, str],
    annotation_df: Optional[pd.DataFrame] = None,
) -> None:
    """
    Mutates G in-place - adds:
        * datatype_color, datatype_shape, node_size
        * All annotation columns as double semicolon-separated strings (if annotation_df supplied)
        * Handles multiple annotations per feature by storing as ";;"-separated strings
    """
    # Color / shape based on prefix
    node_names = np.array(list(G.nodes()))
    # Vectorised prefix lookup
    node_pref = np.empty(len(node_names), dtype=object)
    node_pref[:] = ""
    for pref in prefixes:
        hits = np.char.startswith(node_names, pref)
        node_pref[hits] = pref

    # Build dicts for networkx.set_node_attributes
    color_dict = {name: color_map.get(p, "gray") for name, p in zip(node_names, node_pref)}
    shape_dict = {name: shape_map.get(p, "Rectangle") for name, p in zip(node_names, node_pref)}
    nx.set_node_attributes(G, color_dict, "datatype_color")
    nx.set_node_attributes(G, shape_dict, "datatype_shape")
    nx.set_node_attributes(G, 10, "node_size")

    # Add all annotation columns as separate node attributes: each feature's distinct values (in
    # order of appearance, "Unassigned" and missing values left out) joined by ";;", or "Unassigned"
    if annotation_df is not None and not annotation_df.empty:
        ann = annotation_df if "feature_id" in annotation_df.columns else annotation_df.reset_index()
        nodes = list(G.nodes())
        ann = ann[ann["feature_id"].isin(set(nodes))]
        annotation_columns = [col for col in annotation_df.columns if col != "feature_id"]
        log.info(f"Processing {len(ann)} annotation rows for {len(nodes)} nodes...")
        long = ann.melt(id_vars="feature_id", value_vars=annotation_columns, var_name="column", value_name="value")
        long = long[long["value"].notna() & (long["value"] != "Unassigned")]
        long = long.assign(value=long["value"].astype(str)).drop_duplicates(["column", "feature_id", "value"])
        joined = long.groupby(["column", "feature_id"], sort=False)["value"].agg(";;".join)
        for col in annotation_columns:
            values = dict.fromkeys(nodes, "Unassigned")
            if col in joined.index.get_level_values(0):
                values.update(joined.loc[col].to_dict())
            nx.set_node_attributes(G, values, col)
        log.info(f"Added {len(annotation_columns)} annotation attributes to {len(nodes)} nodes")
        log.info(f"Nodes with at least one annotation: {long['feature_id'].nunique()}")


def _recursively_split_large_modules(
    modules: List[Tuple[str, nx.Graph]],
    method: str,
    max_module_size: int,
    max_depth: int = 5,
    _depth: int = 0,
    **kwargs,
) -> List[Tuple[str, nx.Graph]]:
    """Recursively re-cluster any module exceeding `max_module_size`.

    Repeatedly applies `_detect_submodules(method, **kwargs)` to oversized
    modules until every resulting module is at or below `max_module_size`,
    the module can no longer be split (a single re-clustering pass returns
    only 1 community, i.e. no further structure to find), or `max_depth`
    recursive splits have been attempted (safety valve against pathological
    cases, e.g. a dense clique that never subdivides).

    Parameters
    ----------
    modules : list of (name, subgraph)
        Output of `_detect_submodules`.
    method : str
        Same `_detect_submodules` method to use for re-splitting oversized
        modules. Typically "louvain" or "leiden" (methods with a tunable
        resolution/granularity knob); other methods will simply be
        re-invoked with the same fixed behavior each time, which may not
        produce a different split on retry.
    max_module_size : int
        Hard cap on the number of nodes allowed per final module.
    max_depth : int
        Maximum recursion depth per oversized module, to guarantee termination.
    **kwargs
        Forwarded to `_detect_submodules` on each re-clustering attempt
        (e.g. `resolution=2.0` for louvain/leiden).

    Returns
    -------
    list of (name, subgraph)
        Final module list, re-numbered sequentially as "submodule_1", "submodule_2", ...
    """
    final_modules: List[Tuple[str, nx.Graph]] = []

    for name, subgraph in modules:
        if subgraph.number_of_nodes() <= max_module_size or _depth >= max_depth:
            final_modules.append((name, subgraph))
            continue

        sub_result = _detect_submodules(subgraph, method=method, **kwargs)

        if len(sub_result) <= 1:
            # Method found no further structure to split on -- stop recursing
            # on this branch even though it's still oversized.
            log.warning(
                f"Module '{name}' has {subgraph.number_of_nodes()} nodes "
                f"(exceeds max_module_size={max_module_size}) but could not be "
                f"split further by method='{method}' with the given kwargs."
            )
            final_modules.append((name, subgraph))
            continue

        # Recurse in case any of the newly split pieces are STILL too large
        final_modules.extend(
            _recursively_split_large_modules(
                sub_result, method=method, max_module_size=max_module_size,
                max_depth=max_depth, _depth=_depth + 1, **kwargs,
            )
        )

    # Re-number sequentially for clean, final submodule names
    return [(f"submodule_{i+1}", g) for i, (_, g) in enumerate(final_modules)]

def _detect_submodules(
    G: nx.Graph,
    method: str,
    max_module_size: int | None = None,
    split_max_depth: int = 5,
    **kwargs,
) -> List[Tuple[str, nx.Graph]]:
    """
    Returns a list of (module_name, subgraph) tuples.
    Supported ``method`` values:
        * "subgraphs" - simple connected components
        * "louvain" - python-louvain (supports `resolution` kwarg; >1.0 = more, smaller modules)
        * "leiden" - leidenalg (requires igraph; supports `resolution` kwarg via
          RBConfigurationVertexPartition by default, or pass `partition_type` explicitly)
        * "k_clique" - k-clique communities
        * "greedy_modularity" - greedy modularity maximization
        * "label_propagation" - asynchronous label propagation
        * "girvan_newman" - Girvan-Newman method

    ``kwargs`` are forwarded to the specific implementation. ``seed`` (default 0)
    seeds the randomised methods (louvain, leiden, label_propagation) so that
    repeated runs give identical modules.

    Louvain and Leiden both use the absolute edge weight ``|r|``: modularity
    (and Leiden's RBConfiguration quality) is not defined for negative weights.
    With ``keep_negative: true`` anti-correlated features therefore count as
    connected, exactly like positively correlated ones.

    Parameters
    ----------
    max_module_size : int, optional
        If set, any module larger than this is recursively re-clustered
        (using the same `method`/`kwargs`) until every module is at or
        below this size or can no longer be subdivided. Use this to enforce
        a hard granularity cap when resolution tuning alone isn't enough
        (e.g. due to modularity's resolution-limit on very large modules).
    split_max_depth : int
        Max recursion depth per oversized module when `max_module_size` is set.
    """
    if method == "subgraphs":
        comps = nx.connected_components(G)
        result = [(f"submodule_{i+1}", G.subgraph(c).copy())
                  for i, c in enumerate(comps)]

    elif method == "louvain":
        resolution = kwargs.get("resolution", 1.0)
        G_abs = G.copy()
        for u, v, data in G_abs.edges(data=True):
            if 'weight' in data:
                data['weight'] = abs(data['weight'])
        partition = community_louvain.best_partition(
            G_abs, weight="weight", resolution=resolution, random_state=kwargs.get("seed", 0)
        )
        modules: Dict[int, List[str]] = {}
        for node, comm in partition.items():
            modules.setdefault(comm, []).append(node)
        result = [(f"submodule_{i+1}", G.subgraph(nodes).copy())
                  for i, (comm, nodes) in enumerate(sorted(modules.items()))]

    elif method == "leiden":
        resolution = kwargs.get("resolution", 1.0)
        ig_g = ig.Graph.from_networkx(G)
        node_names = list(G.nodes())
        ig_g.vs["name"] = node_names
        weights = [abs(w) for w in ig_g.es["weight"]] if "weight" in ig_g.es.attributes() else None
        partition_type = kwargs.get("partition_type", leidenalg.RBConfigurationVertexPartition)
        partition = leidenalg.find_partition(
            ig_g, partition_type, weights=weights, resolution_parameter=resolution,
            seed=kwargs.get("seed", 0),
        )
        result = []
        for i, community in enumerate(partition):
            nodes = [ig_g.vs[idx]["name"] for idx in community]
            result.append((f"submodule_{i+1}", G.subgraph(nodes).copy()))

    elif method == "k_clique":
        k: int = kwargs.get("k", 3)
        communities = nx.community.k_clique_communities(G, k)
        result = [(f"submodule_{i+1}", G.subgraph(nodes).copy())
                  for i, nodes in enumerate(communities)]

    elif method == "greedy_modularity":
        weight = kwargs.get("weight", "weight")
        resolution = kwargs.get("resolution", 1)
        cutoff = kwargs.get("cutoff", 1)
        best_n = kwargs.get("best_n", None)
        communities = nx.community.greedy_modularity_communities(
            G, weight=weight, resolution=resolution, cutoff=cutoff, best_n=best_n
        )
        result = [(f"submodule_{i+1}", G.subgraph(nodes).copy())
                  for i, nodes in enumerate(communities)]

    elif method == "label_propagation":
        weight = kwargs.get("weight", "weight")
        seed = kwargs.get("seed", 0)
        communities = nx.community.asyn_lpa_communities(G, weight=weight, seed=seed)
        result = [(f"submodule_{i+1}", G.subgraph(nodes).copy())
                  for i, nodes in enumerate(communities)]

    elif method == "girvan_newman":
        level: int = kwargs.get("level", 0)
        most_valuable_edge = kwargs.get("most_valuable_edge", None)
        communities_generator = nx.community.girvan_newman(G, most_valuable_edge=most_valuable_edge)
        for i, communities in enumerate(communities_generator):
            if i == level:
                break
        result = [(f"submodule_{i+1}", G.subgraph(nodes).copy())
                  for i, nodes in enumerate(communities)]

    else:
        valid_methods = [
            "subgraphs", "louvain", "leiden",
            "k_clique", "greedy_modularity",
            "label_propagation", "girvan_newman"
        ]
        raise ValueError(
            f"Invalid submodule method '{method}'. "
            f"Choose from: {', '.join(valid_methods)}"
        )

    if max_module_size is not None:
        result = _recursively_split_large_modules(
            result, method=method, max_module_size=max_module_size,
            max_depth=split_max_depth, **kwargs,
        )

    return result

def plot_correlation_network(
    corr_table: pd.DataFrame,
    integrated_data: pd.DataFrame,
    integrated_metadata: pd.DataFrame,
    output_dir: str,
    output_filenames: Dict[str, str],
    datasets: List = None,
    annotation_df: Optional[pd.DataFrame] = None,
    submodule_mode: str = "louvain",
    module_resolution: float = 1.0,
    max_module_size: Optional[int] = 400,
    seed: int = 0,
    network_layout: str = None,
    show_network_plot: bool = False,
) -> None:
    """
    Build a correlation graph from a long-format table, optionally
    detect submodules (connected components, Louvain, Leiden)
    and write everything to disk.

    datasets : List, optional
        List of dataset objects with annotation_table attributes
    submodule_mode : str, default "louvain"
        Community-detection method passed to ``_detect_submodules``.
    module_resolution : float, default 1.0
        Louvain/Leiden resolution; > 1 gives more, smaller modules.
    max_module_size : int or None, default 400
        Modules larger than this are re-clustered until they fit (or cannot be
        split further). ``None`` disables the split.
    seed : int, default 0
        Random seed for Louvain/Leiden, so repeated runs give identical modules.
    show_network_plot : bool, default False
        If True, render the interactive Plotly network widget inline in the
        notebook.  Set to False (default) to skip rendering and save time
        when running the workflow programmatically.
    """

    # Get all unique features
    all_features = pd.Index(sorted(set(corr_table["feature_1"]).union(set(corr_table["feature_2"]))))
    all_prefixes = [ds.dataset_name + "_" for ds in datasets]
    present_prefixes = [p for p in all_prefixes if any(f.startswith(p) for f in all_features)]

    # Pivot and reindex to ensure square matrix
    correlation_df = corr_table.pivot(index="feature_2", columns="feature_1", values="correlation").reindex(index=all_features, columns=all_features, fill_value=0.0)

    # Build sparse adjacency (edges only above cutoff)
    sparse_adj = _build_sparse_adj(correlation_df, present_prefixes)

    # Create networkx graph (node names = original feature IDs)
    G = _graph_from_sparse(sparse_adj, correlation_df.index.to_numpy())
    log.info(f"Graph built -  {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")

    # Node aesthetics (color / shape) and optional annotation
    log.info("Assigning node attributes...")
    color_map, shape_map = _make_prefix_maps(present_prefixes)
    _assign_node_attributes(G, present_prefixes, color_map, shape_map, annotation_df)

    # Remove tiny isolated components
    tiny = [c for c in nx.connected_components(G) if len(c) < 3]
    if tiny:
        G.remove_nodes_from({n for comp in tiny for n in comp})
        log.info(f"\tRemoved {len(tiny)} tiny components (<3 nodes).")

    # Export the raw graph (before submodule annotation)
    nx.write_graphml(G, os.path.join(output_dir, output_filenames["graph"]))
    edge_table = nx.to_pandas_edgelist(G)
    node_table = pd.DataFrame.from_dict(dict(G.nodes(data=True)), orient="index")
    write_integration_file(data=node_table, output_dir=output_dir, filename=output_filenames["node_table"], indexing=True, index_label="node_id")
    write_integration_file(data=edge_table, output_dir=output_dir, filename=output_filenames["edge_table"], indexing=True, index_label="edge_index")
    log.info("\tRaw graph, node table and edge table written to disk.")

    # submodule detection
    if submodule_mode != "none":
        log.info(f"Detecting submodules using '{submodule_mode}'...")
        submods = _detect_submodules(
            G,
            method=submodule_mode,
            resolution=module_resolution,
            max_module_size=max_module_size,
            seed=seed,
        )
        
        # Always annotate nodes with submodule information, even if only one submodule
        if submods:
            _annotate_and_save_submodules(
                submods,
                G,
                output_filenames,
                integrated_data,
                integrated_metadata,
                save_plots=True,
            )
        else:
            # If no submodules were found, assign all nodes to a single submodule
            log.info("No submodules detected, assigning all nodes to 'submodule_1'")
            for node in G.nodes():
                G.nodes[node]["submodule"] = "submodule_1"
                G.nodes[node]["submodule_color"] = "#440154"  # First viridis color

        # Re-write the *main* graph (now enriched with submodule attributes)
        nx.write_graphml(G, os.path.join(output_dir, output_filenames["graph"]))
        edge_table = nx.to_pandas_edgelist(G)
        node_table = pd.DataFrame.from_dict(dict(G.nodes(data=True)), orient="index")
        write_integration_file(data=node_table, output_dir=output_dir, filename=output_filenames["node_table"], indexing=True, index_label="node_id")
        write_integration_file(data=edge_table, output_dir=output_dir, filename=output_filenames["edge_table"], indexing=True, index_label="edge_index")
        log.info("\tMain graph updated with submodule annotations and written to disk.")

    # interactive plot (opt-in)
    if show_network_plot:
        log.info("Rendering interactive network in notebook…")
        color_attr = "submodule_color" if submodule_mode != "none" else "datatype_color"
        log.info("Pre-computing network layout...")
        widget = _nx_to_plotly_widget(
            _display_graph(G),
            node_color_attr=color_attr,
            node_size_attr="node_size",
            layout=network_layout,
            seed=1111,
        )
        display(widget)
    else:
        log.info("Network plot skipped (show_network_plot=False). Set show_network_plot=True to render inline.")

    # Add unified 'group' column as alias for 'submodule' for downstream compatibility
    if 'submodule' in node_table.columns:
        node_table['group'] = node_table['submodule']
        write_integration_file(data=node_table, output_dir=output_dir, filename=output_filenames["node_table"], indexing=True, index_label="node_id")

    return node_table, edge_table


def save_grouping_structure(output_dir: Optional[str], name: str, table: pd.DataFrame,
                            leaf_ids=None, meta: Optional[dict] = None) -> None:
    """Persist a grouping method's native structure (linkage, condensed tree...) to
    ``<output_dir>/grouping_structure/`` so the explorer can show it faithfully."""
    if not output_dir:
        return
    out = Path(output_dir) / "grouping_structure"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{name}.csv", index=False)
    if leaf_ids is not None:
        pd.Series(list(leaf_ids), name="feature_id").to_csv(out / f"{name}_leaf_ids.csv", index=False)
    with open(out / f"{name}.json", "w") as fh:
        json.dump(meta or {}, fh, indent=2, default=str)


def group_features_hierarchical(
    data: pd.DataFrame,
    distance_metric: str = "correlation",
    linkage_method: str = "average",
    height_cutoff: float = 0.3,
    output_dir: str = None,
    output_filenames: Dict[str, str] = None,
    datasets: List = None,
    annotation_df: Optional[pd.DataFrame] = None,
    integrated_data: pd.DataFrame = None,
    integrated_metadata: pd.DataFrame = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Group features by hierarchical clustering of their LFC vectors.

    Parameters
    ----------
    data : pd.DataFrame
        LFC matrix with features as rows and comparisons as columns.
    distance_metric : str
        scipy pdist metric, default "correlation" (= 1 - Pearson r, range 0-2).
    linkage_method : str
        scipy linkage method, default "average". ``ward``, ``centroid`` and
        ``median`` are only valid with ``distance_metric="euclidean"``.
    height_cutoff : float
        fcluster distance threshold, in the units of ``distance_metric``
        (correlation distance: 0 = r of 1, 1 = r of 0, 2 = r of -1). Default 0.3.
    output_dir : str
        Directory to write output files.
    output_filenames : Dict[str, str]
        Dict with keys "node_table" and "edge_table".
    datasets : List
        List of dataset objects with a .dataset_name attribute (used for
        node coloring).
    annotation_df : pd.DataFrame, optional
        Feature annotation table; merged on feature ID if provided.
    integrated_data : pd.DataFrame
        Not used for clustering; accepted for API consistency.
    integrated_metadata : pd.DataFrame
        Not used for clustering; accepted for API consistency.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (node_table, edge_table) where node_table is indexed by feature ID
        with a 'group' column, and edge_table is empty.
    """
    from scipy.spatial.distance import pdist
    from scipy.cluster.hierarchy import linkage, fcluster

    if linkage_method in ("ward", "centroid", "median") and distance_metric != "euclidean":
        raise ValueError(
            f"linkage_method='{linkage_method}' assumes Euclidean distances but "
            f"distance_metric='{distance_metric}'. Use distance_metric: euclidean, or a "
            "linkage_method that works with any distance (average, complete, single, weighted)."
        )

    log.info("Grouping features by hierarchical clustering...")

    # Drop non-numeric columns, handle NaN
    numeric_data = data.select_dtypes(include=[np.number])
    numeric_data = numeric_data.loc[~numeric_data.isna().all(axis=1)]
    numeric_data = numeric_data.fillna(0)

    # Compute pairwise distances and run linkage
    dist = pdist(numeric_data.values, metric=distance_metric)
    Z = linkage(dist, method=linkage_method)
    labels = fcluster(Z, t=height_cutoff, criterion='distance')
    save_grouping_structure(output_dir, "hierarchical_linkage", pd.DataFrame(
        Z, columns=["left", "right", "distance", "size"]),
        leaf_ids=numeric_data.index, meta={"distance_metric": distance_metric,
                                           "linkage_method": linkage_method, "height_cutoff": height_cutoff})

    # Build group series
    group_series = pd.Series(
        [f"group_{lbl}" for lbl in labels],
        index=numeric_data.index,
        name="group",
    )

    # Determine prefix color/shape maps
    feature_ids = numeric_data.index.tolist()
    all_prefixes = [ds.dataset_name + "_" for ds in (datasets or [])]
    present_prefixes = [p for p in all_prefixes if any(f.startswith(p) for f in feature_ids)]
    color_map, shape_map = _make_prefix_maps(present_prefixes)

    # Assign color and shape per feature
    def _get_color(fid):
        for p in present_prefixes:
            if fid.startswith(p):
                return color_map.get(p, "gray")
        return "gray"

    def _get_shape(fid):
        for p in present_prefixes:
            if fid.startswith(p):
                return shape_map.get(p, "circle")
        return "circle"

    node_table = pd.DataFrame({
        "group": group_series,
        "datatype_color": [_get_color(f) for f in feature_ids],
        "datatype_shape": [_get_shape(f) for f in feature_ids],
    }, index=feature_ids)
    node_table.index.name = "node_id"

    # Merge annotation columns if provided
    if annotation_df is not None and not annotation_df.empty:
        ann = annotation_df.copy()
        if 'feature_id' in ann.columns:
            ann = ann.set_index('feature_id')
        ann_cols = [c for c in ann.columns if c not in node_table.columns]
        node_table = node_table.join(ann[ann_cols], how='left')

    n_groups = node_table['group'].nunique()
    log.info(f"\tHierarchical clustering found {n_groups} groups across {len(node_table)} features.")

    # Write outputs
    write_integration_file(data=node_table, output_dir=output_dir, filename=output_filenames["node_table"], indexing=True, index_label="node_id")
    empty_edge_table = pd.DataFrame(columns=['source', 'target', 'weight'])
    write_integration_file(data=empty_edge_table, output_dir=output_dir, filename=output_filenames["edge_table"], indexing=True, index_label="edge_index")

    return node_table, empty_edge_table


def group_features_hdbscan(
    data: pd.DataFrame,
    metric: str = "euclidean",
    min_cluster_size: int = 5,
    min_samples: int = 3,
    output_dir: str = None,
    output_filenames: Dict[str, str] = None,
    datasets: List = None,
    annotation_df: Optional[pd.DataFrame] = None,
    integrated_data: pd.DataFrame = None,
    integrated_metadata: pd.DataFrame = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Group features using HDBSCAN density-based clustering on their LFC vectors.

    Parameters
    ----------
    data : pd.DataFrame
        LFC matrix with features as rows and comparisons as columns.
    metric : str
        HDBSCAN distance metric, default "euclidean". If "correlation" is
        passed, a correlation distance matrix is precomputed and
        metric="precomputed" is used internally.
    min_cluster_size : int
        Minimum group size, default 5.
    min_samples : int
        Core point threshold, default 3.
    output_dir : str
        Directory to write output files.
    output_filenames : Dict[str, str]
        Dict with keys "node_table" and "edge_table".
    datasets : List
        List of dataset objects with a .dataset_name attribute.
    annotation_df : pd.DataFrame, optional
        Feature annotation table; merged on feature ID if provided.
    integrated_data : pd.DataFrame
        Not used for clustering; accepted for API consistency.
    integrated_metadata : pd.DataFrame
        Not used for clustering; accepted for API consistency.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (node_table, edge_table) where node_table is indexed by feature ID
        with a 'group' column, and edge_table is empty.
    """
    try:
        import hdbscan
    except ImportError:
        raise ImportError(
            "The 'hdbscan' package is required for group_features_hdbscan(). "
            "Install it with: pip install hdbscan"
        )

    from scipy.spatial.distance import pdist, squareform

    log.info("Grouping features by HDBSCAN clustering...")

    # Drop non-numeric columns, handle NaN
    numeric_data = data.select_dtypes(include=[np.number])
    numeric_data = numeric_data.fillna(0)

    # Handle correlation metric (not natively supported by HDBSCAN)
    if metric == "correlation":
        X = squareform(pdist(numeric_data.values, metric='correlation'))
        hdbscan_metric = "precomputed"
    else:
        X = numeric_data.values
        hdbscan_metric = metric

    # Run HDBSCAN
    clusterer = hdbscan.HDBSCAN(
        metric=hdbscan_metric,
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
    )
    raw_labels = clusterer.fit_predict(X)
    try:
        tree = clusterer.condensed_tree_.to_pandas()
        selected = clusterer.condensed_tree_._select_clusters()
        save_grouping_structure(output_dir, "hdbscan_condensed_tree", tree, leaf_ids=numeric_data.index,
                                meta={"metric": metric, "min_cluster_size": min_cluster_size,
                                      "min_samples": min_samples,
                                      # label i (group_{i+1}) is condensed-tree node selected[i]
                                      "selected_clusters": [int(c) for c in selected]})
    except Exception as exc:
        log.warning(f"Could not save HDBSCAN condensed tree: {exc}")

    # Map labels: -1 → "noise", others → "group_{label+1}"
    group_labels = [
        "noise" if lbl == -1 else f"group_{lbl + 1}"
        for lbl in raw_labels
    ]

    feature_ids = numeric_data.index.tolist()

    # Determine prefix color/shape maps
    all_prefixes = [ds.dataset_name + "_" for ds in (datasets or [])]
    present_prefixes = [p for p in all_prefixes if any(f.startswith(p) for f in feature_ids)]
    color_map, shape_map = _make_prefix_maps(present_prefixes)

    def _get_color(fid):
        for p in present_prefixes:
            if fid.startswith(p):
                return color_map.get(p, "gray")
        return "gray"

    def _get_shape(fid):
        for p in present_prefixes:
            if fid.startswith(p):
                return shape_map.get(p, "circle")
        return "circle"

    node_table = pd.DataFrame({
        "group": group_labels,
        "datatype_color": [_get_color(f) for f in feature_ids],
        "datatype_shape": [_get_shape(f) for f in feature_ids],
    }, index=feature_ids)
    node_table.index.name = "node_id"

    # Merge annotation columns if provided
    if annotation_df is not None and not annotation_df.empty:
        ann = annotation_df.copy()
        if 'feature_id' in ann.columns:
            ann = ann.set_index('feature_id')
        ann_cols = [c for c in ann.columns if c not in node_table.columns]
        node_table = node_table.join(ann[ann_cols], how='left')

    n_groups = sum(1 for g in group_labels if g != "noise")
    n_noise = sum(1 for g in group_labels if g == "noise")
    unique_groups = len(set(g for g in group_labels if g != "noise"))
    log.info(f"\tHDBSCAN found {unique_groups} groups across {n_groups} features; {n_noise} features assigned to noise.")

    # Write outputs
    write_integration_file(data=node_table, output_dir=output_dir, filename=output_filenames["node_table"], indexing=True, index_label="node_id")
    empty_edge_table = pd.DataFrame(columns=['source', 'target', 'weight'])
    write_integration_file(data=empty_edge_table, output_dir=output_dir, filename=output_filenames["edge_table"], indexing=True, index_label="edge_index")

    return node_table, empty_edge_table


def _minmax_scale_rows(X: np.ndarray) -> np.ndarray:
    """Scale each row (feature) of ``X`` to [0, 1]; constant rows become all zeros."""
    X = np.asarray(X, dtype=np.float64)
    lo = X.min(axis=1, keepdims=True)
    span = X.max(axis=1, keepdims=True) - lo
    return np.divide(X - lo, span, out=np.zeros_like(X), where=span > 0)


def _nmf_assign_components(W: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Assign each feature (row of ``W``) to its dominant NMF component.

    ``W @ H`` is unchanged by ``W[:, c] * s``, ``H[c, :] / s``, so raw W loadings
    are not comparable across components. Each component is first rescaled so
    that ``||H[c, :]|| = 1`` (moving the scale into ``W``); the assignment is the
    argmax of the rescaled loadings.
    """
    h_norm = np.linalg.norm(H, axis=1)
    h_norm[h_norm == 0] = 1.0
    return np.argmax(W * h_norm[np.newaxis, :], axis=1)


def _nmf_fit(
    X: np.ndarray,
    k_min: int,
    k_max: int,
    n_runs: int,
    max_iter: int,
    seed: int,
) -> Tuple[int, np.ndarray]:
    """Choose k by the reconstruction-error elbow and return the final assignment.

    ``X`` must be non-negative (features x columns). Returns
    ``(best_k, assignments)`` where ``assignments[i]`` is the component of row i.
    """
    from sklearn.decomposition import NMF as _NMF

    n_features, n_columns = X.shape
    if k_min < 2:
        raise ValueError(f"NMF k_min must be at least 2; got k_min={k_min}.")
    if k_min >= n_columns:
        raise ValueError(
            f"NMF k_min={k_min} must be smaller than the number of columns ({n_columns}) "
            "in the grouping matrix. Lower k_min."
        )
    k_max_eff = min(k_max, n_features - 1, n_columns - 1)
    if k_max_eff < k_min:
        raise ValueError(
            f"NMF effective k_max = min(k_max={k_max}, n_columns - 1 = {n_columns - 1}, "
            f"n_features - 1 = {n_features - 1}) = {k_max_eff} is below k_min={k_min}."
        )

    def _restarts(k: int, n: int) -> Tuple[List[float], np.ndarray, np.ndarray]:
        """Fit ``n`` random restarts (seeds seed..seed+n-1); return all errors and the best W, H."""
        errs, best = [], (np.inf, None, None)
        for run in range(n):
            model = _NMF(n_components=k, init="random", max_iter=max_iter, random_state=seed + run)
            W = model.fit_transform(X)
            H = model.components_
            err = float(np.linalg.norm(X - W @ H, "fro"))
            errs.append(err)
            if err < best[0]:
                best = (err, W, H)
        return errs, best[1], best[2]

    k_range = list(range(k_min, k_max_eff + 1))
    errors: List[float] = []
    log.info(f"  Evaluating k = {k_min}…{k_max_eff} ({n_runs} runs each)...")
    for k in k_range:
        run_errors, _, _ = _restarts(k, n_runs)
        errors.append(float(np.median(run_errors)))
        log.info(f"    k={k}: median reconstruction error = {errors[-1]:.4f}")

    # Elbow: the point farthest from the straight line joining the first and last
    # points of the error curve, with both axes scaled to [0, 1] so the choice
    # does not depend on the units of k or of the error.
    if len(k_range) < 3 or errors[0] == errors[-1]:
        best_k = k_min
    else:
        kx = (np.array(k_range, dtype=float) - k_range[0]) / (k_range[-1] - k_range[0])
        ey = (np.array(errors) - errors[-1]) / (errors[0] - errors[-1])
        # Line from (0, 1) to (1, 0): distance is proportional to |x + y - 1|
        best_k = k_range[int(np.argmax(np.abs(kx + ey - 1.0)))]

    log.info(f"  Elbow detected at k={best_k}. Fitting final NMF model...")
    _, best_W, best_H = _restarts(best_k, max(n_runs, 5))
    return best_k, _nmf_assign_components(best_W, best_H)


def group_features_nmf(
    data: pd.DataFrame,
    k_min: int = 2,
    k_max: int = 30,
    n_runs: int = 3,
    max_iter: int = 500,
    seed: int = 0,
    output_dir: str = None,
    output_filenames: Dict[str, str] = None,
    datasets: List = None,
    annotation_df: Optional[pd.DataFrame] = None,
    integrated_data: pd.DataFrame = None,
    integrated_metadata: pd.DataFrame = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Group features using Non-negative Matrix Factorization (NMF) with automatic
    component selection via reconstruction-error elbow detection.

    Each feature (row) is min-max scaled to [0, 1] before factorization, so
    every feature contributes its *pattern* across columns on the same scale
    and z-scores/LFCs become non-negative without adding a shared offset.
    Constant features carry no pattern and are dropped.

    For each candidate k in ``[k_min, k_max]``, NMF is run ``n_runs`` times
    from random initialisations (``random_state = seed + run``) and the median
    reconstruction error (Frobenius norm of ``X − WH``) is recorded.  The
    optimal k is chosen at the elbow of the error curve: the point farthest
    from the line joining the first and last points, with both axes scaled to
    [0, 1].  The final model is the lowest-error of ``max(n_runs, 5)``
    restarts at that k.

    Each component is rescaled so that its H row has unit norm (removing the
    W/H scale ambiguity), and each feature is assigned to the component with
    the highest rescaled W loading.

    Parameters
    ----------
    data : pd.DataFrame
        Feature matrix (features x columns).  Can contain negative values
        (LFC or Z-score); each row is min-max scaled internally.
    k_min : int
        Minimum number of NMF components to evaluate (default 2). Must be at
        least 2 and smaller than the number of columns.
    k_max : int
        Maximum number of NMF components to evaluate (default 30). Capped at
        ``n_columns − 1`` (and ``n_features − 1``).
    n_runs : int
        Number of random restarts per k (default 3).
    max_iter : int
        Maximum NMF iterations per run (default 500).
    seed : int
        Base random seed for the restarts (default 0).
    output_dir : str
        Directory to write output files.
    output_filenames : Dict[str, str]
        Dict with keys ``"node_table"`` and ``"edge_table"``.
    datasets : List
        Dataset objects with a ``.dataset_name`` attribute (used for coloring).
    annotation_df : pd.DataFrame, optional
        Feature annotation table; merged on feature ID if provided.
    integrated_data : pd.DataFrame
        Accepted for API consistency; not used.
    integrated_metadata : pd.DataFrame
        Accepted for API consistency; not used.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        ``(node_table, edge_table)`` where ``node_table`` is indexed by
        feature ID with a ``'group'`` column, and ``edge_table`` is empty.
    """
    log.info("Grouping features by NMF with automatic k selection (elbow method)...")

    # Drop non-numeric columns and constant rows (no pattern to factorize)
    numeric_data = data.select_dtypes(include=[np.number]).fillna(0)
    constant = numeric_data.max(axis=1) == numeric_data.min(axis=1)
    if constant.any():
        log.info(f"  Dropping {int(constant.sum())} constant features (no pattern to factorize).")
    numeric_data = numeric_data.loc[~constant]

    X = _minmax_scale_rows(numeric_data.values)
    best_k, component_assignments = _nmf_fit(
        X, k_min=k_min, k_max=k_max, n_runs=n_runs, max_iter=max_iter, seed=seed
    )
    group_labels = [f"group_{c + 1}" for c in component_assignments]

    feature_ids = numeric_data.index.tolist()
    all_prefixes = [ds.dataset_name + "_" for ds in (datasets or [])]
    present_prefixes = [p for p in all_prefixes if any(f.startswith(p) for f in feature_ids)]
    color_map, shape_map = _make_prefix_maps(present_prefixes)

    def _get_color(fid):
        for p in present_prefixes:
            if fid.startswith(p):
                return color_map.get(p, "gray")
        return "gray"

    def _get_shape(fid):
        for p in present_prefixes:
            if fid.startswith(p):
                return shape_map.get(p, "circle")
        return "circle"

    node_table = pd.DataFrame({
        "group": group_labels,
        "datatype_color": [_get_color(f) for f in feature_ids],
        "datatype_shape": [_get_shape(f) for f in feature_ids],
    }, index=feature_ids)
    node_table.index.name = "node_id"

    if annotation_df is not None and not annotation_df.empty:
        ann = annotation_df.copy()
        if 'feature_id' in ann.columns:
            ann = ann.set_index('feature_id')
        ann_cols = [c for c in ann.columns if c not in node_table.columns]
        node_table = node_table.join(ann[ann_cols], how='left')

    n_groups = node_table['group'].nunique()
    log.info(f"  NMF grouping complete: k={best_k}, {n_groups} groups across {len(node_table)} features.")

    write_integration_file(data=node_table, output_dir=output_dir, filename=output_filenames["node_table"], indexing=True, index_label="node_id")
    empty_edge_table = pd.DataFrame(columns=['source', 'target', 'weight'])
    write_integration_file(data=empty_edge_table, output_dir=output_dir, filename=output_filenames["edge_table"], indexing=True, index_label="edge_index")

    return node_table, empty_edge_table


def _symmetric_knn_edges(
    indices: np.ndarray,
    distances: np.ndarray,
    k: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Undirected edge list from k-NN query results (symmetric union).

    ``indices``/``distances`` are (n, m) neighbour indices and cosine distances,
    as returned by ``NNDescent.neighbor_graph`` (the query point itself may
    appear in a row). The first ``k`` non-self neighbours of each row are used.
    Edge i–j exists if j is among the k-NN of i *or* i is among the k-NN of j;
    each unordered pair appears once, as ``(min, max)``, sorted. The weight is
    the cosine similarity ``1 − distance`` clipped at 0 (the larger value when
    both directions were found).

    Returns
    -------
    edges : (n_edges, 2) int array
    weights : (n_edges,) float array
    """
    n = indices.shape[0]
    rows = np.repeat(np.arange(n)[:, None], indices.shape[1], axis=1)
    valid = (indices != rows) & (indices >= 0)          # drop self and pynndescent's -1 padding
    valid &= np.cumsum(valid, axis=1) <= k              # first k real neighbours per row
    i, j = rows[valid], indices[valid].astype(np.int64)
    sim = np.clip(1.0 - distances[valid].astype(np.float64), 0.0, None)
    pairs = pd.DataFrame({"a": np.minimum(i, j), "b": np.maximum(i, j), "w": sim})
    merged = pairs.groupby(["a", "b"], sort=True)["w"].max()
    edges = np.column_stack([merged.index.get_level_values("a"), merged.index.get_level_values("b")])
    return edges.astype(np.int64), merged.to_numpy(dtype=np.float64)


def group_features_leiden_knn(
    data: pd.DataFrame,
    n_neighbors: int = 15,
    resolution_min: float = 0.1,
    resolution_max: float = 2.0,
    resolution_steps: int = 20,
    seed: int = 0,
    output_dir: str = None,
    output_filenames: Dict[str, str] = None,
    datasets: List = None,
    annotation_df: Optional[pd.DataFrame] = None,
    integrated_data: pd.DataFrame = None,
    integrated_metadata: pd.DataFrame = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Group features using Leiden community detection on an approximate
    k-nearest-neighbor graph built from the feature row vectors.

    The k-NN graph is constructed with ``pynndescent`` (O(n log n)) using
    cosine distance, which is appropriate for both Z-scored and LFC vectors.
    The undirected graph is the symmetric union of the k-NN lists (i–j is an
    edge if either is among the other's k nearest neighbours), weighted by
    cosine similarity. Leiden is then run over a sweep of resolution values;
    the resolution that maximises graph modularity is selected automatically.

    Parameters
    ----------
    data : pd.DataFrame
        Feature matrix (features x columns).
    n_neighbors : int
        Number of nearest neighbors per feature (default 15).
    resolution_min : float
        Lower bound of the resolution sweep (default 0.1).
    resolution_max : float
        Upper bound of the resolution sweep (default 2.0).
    resolution_steps : int
        Number of resolution values to evaluate (default 20).
    seed : int
        Random seed for pynndescent and Leiden (default 0).
    output_dir : str
        Directory to write output files.
    output_filenames : Dict[str, str]
        Dict with keys ``"node_table"`` and ``"edge_table"``.
    datasets : List
        Dataset objects with a ``.dataset_name`` attribute.
    annotation_df : pd.DataFrame, optional
        Feature annotation table; merged on feature ID if provided.
    integrated_data : pd.DataFrame
        Accepted for API consistency; not used.
    integrated_metadata : pd.DataFrame
        Accepted for API consistency; not used.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        ``(node_table, edge_table)`` where ``node_table`` is indexed by
        feature ID with a ``'group'`` column, and ``edge_table`` is the k-NN
        graph the communities were found on (``source, target, weight``;
        weight = cosine similarity).
    """
    try:
        from pynndescent import NNDescent
    except ImportError:
        raise ImportError(
            "The 'pynndescent' package is required for group_features_leiden_knn(). "
            "Install it with: pip install pynndescent"
        )

    log.info("Grouping features by Leiden community detection on k-NN graph...")

    numeric_data = data.select_dtypes(include=[np.number]).fillna(0)
    numeric_data = numeric_data.loc[~(numeric_data == 0).all(axis=1)]
    X = numeric_data.values.astype(np.float64)
    n_features = X.shape[0]

    k_eff = min(n_neighbors, n_features - 1)
    if k_eff < 2:
        raise ValueError(
            f"Need at least 3 features for k-NN graph; got {n_features}."
        )

    # Build approximate k-NN graph (k+1 neighbours: the query point itself is returned too)
    log.info(f"  Building approximate k-NN graph (n_neighbors={k_eff}, metric='cosine')...")
    index = NNDescent(X, metric="cosine", n_neighbors=k_eff + 1, random_state=seed)
    indices, distances = index.neighbor_graph

    # Undirected graph = symmetric union of the k-NN lists
    edges, weights = _symmetric_knn_edges(indices, distances, k_eff)
    ig_g = ig.Graph(n=n_features, edges=edges.tolist(), directed=False)
    ig_g.es["weight"] = weights.tolist()
    log.info(f"  k-NN graph: {n_features} nodes, {len(edges)} edges.")

    # Resolution sweep — maximise modularity
    resolutions = np.linspace(resolution_min, resolution_max, resolution_steps)
    best_resolution = float(resolutions[0])
    best_modularity = -np.inf
    best_partition = None

    log.info(f"  Sweeping resolution {resolution_min}…{resolution_max} ({resolution_steps} steps)...")
    for res in resolutions:
        partition = leidenalg.find_partition(
            ig_g,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=float(res),
            seed=seed,
        )
        mod = partition.modularity
        if mod > best_modularity:
            best_modularity = mod
            best_resolution = float(res)
            best_partition = partition

    n_communities = len(best_partition)
    log.info(
        f"  Best resolution={best_resolution:.3f} → "
        f"{n_communities} communities (modularity={best_modularity:.4f})."
    )

    # Build group labels
    membership = best_partition.membership  # list of community IDs per node
    group_labels = [f"group_{m + 1}" for m in membership]

    feature_ids = numeric_data.index.tolist()
    all_prefixes = [ds.dataset_name + "_" for ds in (datasets or [])]
    present_prefixes = [p for p in all_prefixes if any(f.startswith(p) for f in feature_ids)]
    color_map, shape_map = _make_prefix_maps(present_prefixes)

    def _get_color(fid):
        for p in present_prefixes:
            if fid.startswith(p):
                return color_map.get(p, "gray")
        return "gray"

    def _get_shape(fid):
        for p in present_prefixes:
            if fid.startswith(p):
                return shape_map.get(p, "circle")
        return "circle"

    node_table = pd.DataFrame({
        "group": group_labels,
        "datatype_color": [_get_color(f) for f in feature_ids],
        "datatype_shape": [_get_shape(f) for f in feature_ids],
    }, index=feature_ids)
    node_table.index.name = "node_id"

    if annotation_df is not None and not annotation_df.empty:
        ann = annotation_df.copy()
        if 'feature_id' in ann.columns:
            ann = ann.set_index('feature_id')
        ann_cols = [c for c in ann.columns if c not in node_table.columns]
        node_table = node_table.join(ann[ann_cols], how='left')

    n_groups = node_table['group'].nunique()
    log.info(f"  Leiden k-NN grouping complete: {n_groups} groups across {len(node_table)} features.")

    # the graph the communities were found on: the explorer draws it as the run's own network
    ids = numeric_data.index.to_numpy()
    edge_table = pd.DataFrame({"source": ids[edges[:, 0]], "target": ids[edges[:, 1]], "weight": weights})

    write_integration_file(data=node_table, output_dir=output_dir, filename=output_filenames["node_table"], indexing=True, index_label="node_id")
    write_integration_file(data=edge_table, output_dir=output_dir, filename=output_filenames["edge_table"], indexing=True, index_label="edge_index")

    return node_table, edge_table


def _row_pearson_correlation(X: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix between the rows of ``X`` (features x samples).

    Rows are centred and scaled to unit L2 norm, so ``Xn @ Xn.T`` is exactly r.
    A constant row has r = 0 with every other row (and 1 on the diagonal).
    """
    Xc = X - X.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(Xc, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    Xn = Xc / norms
    cor = Xn @ Xn.T
    np.clip(cor, -1.0, 1.0, out=cor)
    np.fill_diagonal(cor, 1.0)
    return cor


def group_features_wgcna(
    data: pd.DataFrame,
    power_range: List[int] = None,
    power: int | None = None,
    r2_threshold: float = 0.85,
    signed: bool = True,
    min_module_size: int = 30,
    merge_cut_height: float = 0.25,
    deep_split: int = 2,
    output_dir: str = None,
    output_filenames: Dict[str, str] = None,
    datasets: List = None,
    annotation_df: Optional[pd.DataFrame] = None,
    integrated_data: pd.DataFrame = None,
    integrated_metadata: pd.DataFrame = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Weighted Gene Co-expression Network Analysis (WGCNA) implemented in pure
    Python using numpy/scipy/sklearn — no R dependency required.

    **Algorithm**

    1. **Soft-threshold (β) selection** — sweeps ``power_range`` values and
       fits a linear model to ``log(k)`` vs ``log(p(k))`` (scale-free topology
       criterion).  The smallest β where R² ≥ ``r2_threshold`` is chosen.
       If ``power`` is set explicitly, the sweep is skipped.

    2. **Adjacency matrix** — ``A_ij = |cor(i,j)|^β`` (unsigned) or
       ``((1 + cor(i,j)) / 2)^β`` (signed, default).

    3. **Topological Overlap Matrix (TOM)** — reduces noise by considering
       shared neighbours:
       ``TOM_ij = (Σ_k A_ik·A_kj + A_ij) / (min(k_i, k_j) + 1 − A_ij)``

    4. **Hierarchical clustering** on ``1 − TOM`` dissimilarity (average linkage).

    5. **Static tree cut** — the dendrogram is cut at a single height. 48
       evenly spaced candidate heights are scanned from the root down; among
       the cuts that give at least one cluster of ``min_module_size``
       features, ``deep_split`` (0–4) picks one (0 = highest such cut, fewer
       and larger modules; 4 = lowest, more and smaller modules). Clusters
       smaller than ``min_module_size`` become ``grey``. This is *not* the
       adaptive Dynamic Tree Cut of the R WGCNA package (which cuts each
       branch at its own height).

    6. **Module merging** — modules whose eigengenes (PC1) are correlated
       above ``1 − merge_cut_height`` are merged.

    7. **Diagnostic outputs** written to ``<output_dir>/wgcna_results/``:

       * ``soft_threshold_plot.pdf`` — R² and mean connectivity vs β
       * ``dendrogram_modules.pdf`` — cluster dendrogram + module colour bar
       * ``module_eigengenes.csv`` — ME × sample matrix
       * ``module_membership_kme.csv`` — feature × module kME table
       * ``intramodular_connectivity_kin.csv`` — per-feature kIN

    Parameters
    ----------
    data : pd.DataFrame
        Feature × samples (or feature × contrasts) matrix.
    power_range : list of int, optional
        β values to sweep for soft-threshold selection.
        Default: ``[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20]``.
    power : int, optional
        If set, skip the soft-threshold sweep and use this β directly.
    r2_threshold : float, default 0.85
        Minimum scale-free topology R² to accept a β value.
    signed : bool, default True
        Use signed adjacency (preserves direction of correlation).
    min_module_size : int, default 30
        Minimum number of features per module.
    deep_split : int, default 2
        0–4; position of the static cut among the valid candidate heights
        (higher = lower cut = more, smaller modules).
    merge_cut_height : float, default 0.25
        Modules with ME correlation > ``1 − merge_cut_height`` are merged.
    output_dir : str
        Base output directory.
    output_filenames : Dict[str, str]
        Dict with keys ``"node_table"`` and ``"edge_table"``.
    datasets : List
        Dataset objects with ``.dataset_name`` attribute.
    annotation_df : pd.DataFrame, optional
        Feature annotation table.
    integrated_data : pd.DataFrame
        Accepted for API consistency; not used.
    integrated_metadata : pd.DataFrame, optional
        Accepted for API consistency; not used (grouping is label-free).

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        ``(node_table, edge_table)`` where ``node_table`` is indexed by
        feature ID with a ``'group'`` column (module assignment), and
        ``edge_table`` is empty. The TOM dendrogram is saved to
        ``grouping_structure/wgcna_linkage*`` for the explorer.
    """
    from scipy.cluster.hierarchy import linkage as _linkage, fcluster as _fcluster, dendrogram as _dendrogram
    from scipy.spatial.distance import squareform as _squareform
    from sklearn.decomposition import PCA as _PCA

    if power_range is None:
        power_range = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20]

    wgcna_dir = os.path.join(output_dir, "wgcna_results")
    os.makedirs(wgcna_dir, exist_ok=True)

    # ── Prepare data matrix ───────────────────────────────────────────────────
    numeric_data = data.select_dtypes(include=[np.number]).fillna(0)
    numeric_data = numeric_data.loc[~(numeric_data == 0).all(axis=1)]
    X = numeric_data.values.astype(np.float64)   # features × samples
    n_features, n_samples = X.shape
    feature_ids = numeric_data.index.tolist()

    log.info(f"WGCNA: {n_features} features × {n_samples} samples/contrasts")

    # ── Step 1: Pearson correlation matrix ────────────────────────────────────
    log.info("WGCNA: Computing Pearson correlation matrix...")
    cor_mat = _row_pearson_correlation(X)

    # ── Step 2: Soft-threshold selection ─────────────────────────────────────
    if power is None:
        log.info(f"WGCNA: Sweeping soft-threshold β ∈ {power_range}...")
        r2_vals, mean_k_vals = [], []
        for beta in power_range:
            if signed:
                adj = ((1.0 + cor_mat) / 2.0) ** beta
            else:
                adj = np.abs(cor_mat) ** beta
            np.fill_diagonal(adj, 0.0)
            k = adj.sum(axis=1)

            # Quantile-based binning instead of equal-width histogram bins,
            # so skewed degree distributions still populate multiple bins.
            nbins = min(20, n_features // 5 + 1)          # same cap you used before
            quantile_edges = np.quantile(k, np.linspace(0, 1, nbins + 1))
            quantile_edges = np.unique(quantile_edges)     # drop duplicate edges (ties in k)
            if len(quantile_edges) < 4:                    # not enough distinct values to bin meaningfully
                r2_vals.append(0.0)
                mean_k_vals.append(float(k.mean()))
                continue

            k_hist, k_edges = np.histogram(k, bins=quantile_edges)
            k_centers = (k_edges[:-1] + k_edges[1:]) / 2
            mask = (k_hist > 0) & (k_centers > 0)
            if mask.sum() < 3:
                r2_vals.append(0.0)
                mean_k_vals.append(float(k.mean()))
                continue

            log_k = np.log10(k_centers[mask])
            log_p = np.log10(k_hist[mask] / k_hist[mask].sum())
            A = np.vstack([log_k, np.ones(len(log_k))]).T
            slope, intercept = np.linalg.lstsq(A, log_p, rcond=None)[0]
            ss_res = np.sum((log_p - (slope * log_k + intercept)) ** 2)
            ss_tot = np.sum((log_p - log_p.mean()) ** 2)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            r2_vals.append(r2 if slope < 0 else 0.0)       # enforce negative-slope criterion
            mean_k_vals.append(float(k.mean()))

        # Choose smallest β with R² ≥ threshold
        chosen_power = None
        for i, beta in enumerate(power_range):
            if r2_vals[i] >= r2_threshold:
                chosen_power = beta
                break
        if chosen_power is None:
            chosen_power = power_range[int(np.argmax(r2_vals))]
            log.warning(
                f"WGCNA: No β reached R²≥{r2_threshold}. "
                f"Using β={chosen_power} (best R²={max(r2_vals):.3f}). "
                "Consider lowering r2_threshold or checking data quality."
            )
        else:
            log.info(f"WGCNA: Selected β={chosen_power} (R²={r2_vals[power_range.index(chosen_power)]:.3f})")

        # Plot soft-threshold diagnostics
        fig_st, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ax1.plot(power_range, r2_vals, "o-", color="#440154")
        ax1.axhline(r2_threshold, color="red", linestyle="--", label=f"R²={r2_threshold}")
        ax1.axvline(chosen_power, color="orange", linestyle=":", label=f"β={chosen_power}")
        ax1.set_xlabel("Soft-threshold power (β)")
        ax1.set_ylabel("Scale-free topology R²")
        ax1.set_title("Soft-threshold selection")
        ax1.legend()
        ax1.set_ylim(0, 1.05)
        ax2.plot(power_range, mean_k_vals, "s-", color="#21908c")
        ax2.axvline(chosen_power, color="orange", linestyle=":", label=f"β={chosen_power}")
        ax2.set_xlabel("Soft-threshold power (β)")
        ax2.set_ylabel("Mean connectivity")
        ax2.set_title("Mean connectivity vs β")
        ax2.legend()
        fig_st.tight_layout()
        fig_st.savefig(os.path.join(wgcna_dir, "soft_threshold_plot.pdf"), bbox_inches="tight")
        plt.close(fig_st)
        log.info(f"WGCNA: Saved soft_threshold_plot.pdf")
    else:
        chosen_power = power
        log.info(f"WGCNA: Using user-specified β={chosen_power}")

    # ── Step 3: Adjacency matrix ──────────────────────────────────────────────
    log.info(f"WGCNA: Building {'signed' if signed else 'unsigned'} adjacency (β={chosen_power})...")
    if signed:
        adj = ((1.0 + cor_mat) / 2.0) ** chosen_power
    else:
        adj = np.abs(cor_mat) ** chosen_power
    np.fill_diagonal(adj, 0.0)
    _mean_k = adj.sum(axis=1).mean()
    log.info(f"WGCNA: β={chosen_power} → mean connectivity={_mean_k:.2f} "
             f"(max possible={n_features - 1}); "
             f"{'network looks near-complete, consider raising β' if _mean_k > 0.3 * (n_features - 1) else 'OK'}")

    # ── Step 4: Topological Overlap Matrix (TOM) ──────────────────────────────
    log.info("WGCNA: Computing Topological Overlap Matrix (TOM)...")
    k = adj.sum(axis=1)                          # connectivity per feature
    # Numerator: shared neighbour overlap + direct connection
    numerator = adj @ adj + adj                  # (n × n)
    # Denominator: min(k_i, k_j) + 1 − A_ij
    ki = k[:, np.newaxis]
    kj = k[np.newaxis, :]
    denominator = np.minimum(ki, kj) + 1.0 - adj
    denominator = np.where(denominator == 0, 1e-10, denominator)
    tom = numerator / denominator
    np.clip(tom, 0.0, 1.0, out=tom)
    np.fill_diagonal(tom, 1.0)
    dissimilarity = 1.0 - tom

    # ── Step 5: Hierarchical clustering ───────────────────────────────────────
    log.info("WGCNA: Hierarchical clustering on TOM dissimilarity...")
    dist_condensed = _squareform(dissimilarity, checks=False)
    Z = _linkage(dist_condensed, method="average")

    # ── Step 6: Static tree cut (one fcluster height chosen via deep_split) ──
    log.info(f"WGCNA: Static tree cut (min_module_size={min_module_size}, deep_split={deep_split})...")
    max_height = Z[:, 2].max()
    log.info(f"WGCNA: dendrogram height range = [0, {max_height:.4f}]")
    if max_height < 0.1:
        raise ValueError("WGCNA: dendrogram is nearly flat (max height < 0.1) — "
                        "TOM dissimilarities show little structure; check adjacency/β.")
    # Scan from coarse (near root) to fine (near leaves); skip the exact endpoints
    candidate_heights = np.linspace(max_height, 0, 50)[1:-1]

    cut_results = []
    for h in candidate_heights:
        labels = _fcluster(Z, t=h, criterion="distance")
        counts = pd.Series(labels).value_counts()
        n_valid = int((counts >= min_module_size).sum())
        cut_results.append((h, n_valid, labels))

    valid_cuts = [c for c in cut_results if c[1] > 0]

    if not valid_cuts:
        log.warning(
            "WGCNA: No cut height produced modules ≥ min_module_size. "
            "All features will be unassigned (grey). "
            "Consider lowering min_module_size or checking TOM/adjacency."
        )
        raw_labels = np.zeros(n_features, dtype=int)
        base_height = None
    else:
        # deep_split (0-4) selects position along the coarse→fine scan:
        # 0 → earliest valid cut (largest height, fewer/larger modules)
        # 4 → latest valid cut (smallest height, more/smaller modules)
        idx = int(round((deep_split / 4.0) * (len(valid_cuts) - 1)))
        idx = min(max(idx, 0), len(valid_cuts) - 1)
        base_height, n_modules_at_height, raw_labels = valid_cuts[idx]
        log.info(
            f"WGCNA: Selected cut height={base_height:.4f} "
            f"({n_modules_at_height} candidate modules ≥ min_module_size, "
            f"deep_split={deep_split} → index {idx}/{len(valid_cuts) - 1})"
        )

    # Merge small modules into "grey" (unassigned)  ── (unchanged, still needed
    # because the chosen height's labels may include some clusters just under
    # min_module_size that weren't part of the n_valid count logic above)
    label_counts = pd.Series(raw_labels).value_counts()
    small_labels = label_counts[label_counts < min_module_size].index
    raw_labels = np.where(np.isin(raw_labels, small_labels), 0, raw_labels)

    # Re-number modules 1..N (0 = grey/unassigned)
    unique_nonzero = sorted(set(raw_labels) - {0})
    remap = {old: new for new, old in enumerate(unique_nonzero, start=1)}
    remap[0] = 0
    module_labels = np.array([remap[l] for l in raw_labels])
    n_modules = len(unique_nonzero)
    log.info(f"WGCNA: {n_modules} modules detected before merging ({(module_labels == 0).sum()} features unassigned)")

    # ── Step 7: Module eigengenes (ME = PC1 per module) ───────────────────────
    log.info("WGCNA: Computing module eigengenes...")
    sample_names = numeric_data.columns.tolist()
    me_dict: Dict[int, np.ndarray] = {}
    for mod_id in range(1, n_modules + 1):
        mask = module_labels == mod_id
        if mask.sum() < 2:
            me_dict[mod_id] = np.zeros(n_samples)
            continue
        mod_X = X[mask]
        pca = _PCA(n_components=1, svd_solver="full")  # exact, deterministic eigengene
        me = pca.fit_transform(mod_X.T).flatten()  # samples × 1 → (n_samples,)
        # Ensure ME is positively correlated with average module expression
        avg = mod_X.mean(axis=0)
        if np.corrcoef(me, avg)[0, 1] < 0:
            me = -me
        me_dict[mod_id] = me

    me_df = pd.DataFrame(
        {f"ME{mod_id}": me_dict[mod_id] for mod_id in range(1, n_modules + 1)},
        index=sample_names,
    )

    # ── Step 8: Module merging ────────────────────────────────────────────────
    if n_modules > 1 and merge_cut_height < 1.0:
        log.info(f"WGCNA: Merging modules with ME correlation > {1 - merge_cut_height:.2f}...")
        me_cor = np.corrcoef(me_df.values.T)
        me_dist = _squareform(1.0 - me_cor, checks=False)
        me_Z = _linkage(me_dist, method="average")
        me_cut = _fcluster(me_Z, t=merge_cut_height, criterion="distance")

        # Build merge map: old module → new module
        merge_map: Dict[int, int] = {}
        for new_id, old_ids in enumerate(
            [np.where(me_cut == c)[0] + 1 for c in sorted(set(me_cut))], start=1
        ):
            for old_id in old_ids:
                merge_map[old_id] = new_id

        module_labels = np.array([
            merge_map.get(l, 0) if l != 0 else 0
            for l in module_labels
        ])
        n_modules_merged = len(set(module_labels) - {0})
        log.info(f"WGCNA: {n_modules_merged} modules after merging")

        # Recompute MEs after merging
        me_dict = {}
        for mod_id in sorted(set(module_labels) - {0}):
            mask = module_labels == mod_id
            if mask.sum() < 2:
                me_dict[mod_id] = np.zeros(n_samples)
                continue
            mod_X = X[mask]
            pca = _PCA(n_components=1, svd_solver="full")  # exact, deterministic eigengene
            me = pca.fit_transform(mod_X.T).flatten()
            avg = mod_X.mean(axis=0)
            if np.corrcoef(me, avg)[0, 1] < 0:
                me = -me
            me_dict[mod_id] = me

        me_df = pd.DataFrame(
            {f"ME{mod_id}": me_dict[mod_id] for mod_id in sorted(me_dict)},
            index=sample_names,
        )

    final_n_modules = len(set(module_labels) - {0})
    log.info(f"WGCNA: Final module count: {final_n_modules}")

    # ── Step 9: Module Membership (kME) ───────────────────────────────────────
    log.info("WGCNA: Computing module membership (kME)...")
    kme_dict: Dict[str, np.ndarray] = {}
    for col in me_df.columns:
        me_vec = me_df[col].values
        kme_col = np.array([
            float(np.corrcoef(X[i], me_vec)[0, 1]) if n_samples > 2 else 0.0
            for i in range(n_features)
        ])
        kme_dict[col] = kme_col

    kme_df = pd.DataFrame(kme_dict, index=feature_ids)
    kme_df.index.name = "feature_id"
    kme_df.to_csv(os.path.join(wgcna_dir, "module_membership_kme.csv"))
    log.info("WGCNA: Saved module_membership_kme.csv")

    # ── Step 10: Intramodular connectivity (kIN) ──────────────────────────────
    log.info("WGCNA: Computing intramodular connectivity (kIN)...")
    kin_values = np.zeros(n_features)
    for mod_id in sorted(set(module_labels) - {0}):
        mask = np.where(module_labels == mod_id)[0]
        if len(mask) < 2:
            continue
        sub_adj = adj[np.ix_(mask, mask)]
        kin_values[mask] = sub_adj.sum(axis=1)

    kin_df = pd.DataFrame({
        "feature_id": feature_ids,
        "module": [f"module_{l}" if l != 0 else "grey" for l in module_labels],
        "kIN": kin_values,
    }).set_index("feature_id")
    kin_df.to_csv(os.path.join(wgcna_dir, "intramodular_connectivity_kin.csv"))
    log.info("WGCNA: Saved intramodular_connectivity_kin.csv")

    # ── Step 11: Module eigengenes table ──────────────────────────────────────
    me_df.to_csv(os.path.join(wgcna_dir, "module_eigengenes.csv"))
    log.info("WGCNA: Saved module_eigengenes.csv")

    # ── Step 12: Dendrogram + module colour bar ───────────────────────────────
    # the tree the modules were cut from, for the explorer's clustering-tree view
    save_grouping_structure(output_dir, "wgcna_linkage", pd.DataFrame(Z, columns=["left", "right", "distance", "size"]),
                            leaf_ids=feature_ids,
                            meta={"distance_metric": "1 - TOM", "linkage_method": "average",
                                  "height_cutoff": None if base_height is None else float(base_height),
                                  "min_module_size": min_module_size, "merge_cut_height": merge_cut_height})

    log.info("WGCNA: Plotting cluster dendrogram with module colour bar...")
    viridis_colors = plt.cm.get_cmap("tab20", max(final_n_modules, 1))
    module_colors = [
        viridis_colors(module_labels[i] - 1) if module_labels[i] != 0 else (0.7, 0.7, 0.7, 1.0)
        for i in range(n_features)
    ]

    fig_dend, (ax_dend, ax_bar) = plt.subplots(
        2, 1, figsize=(max(12, n_features // 50), 6),
        gridspec_kw={"height_ratios": [4, 1]},
    )
    with deep_recursion(n_features):  # a chained tree of thousands of features is thousands of levels deep
        dend = _dendrogram(Z, ax=ax_dend, no_labels=True, color_threshold=0,
                           above_threshold_color="gray", link_color_func=lambda k: "gray")
    ax_dend.set_title("WGCNA Cluster Dendrogram (1 − TOM dissimilarity)")
    ax_dend.set_ylabel("Height")
    ax_dend.set_xticks([])

    # Reorder module colours by dendrogram leaf order
    leaf_order = dend["leaves"]
    bar_colors = [module_colors[i] for i in leaf_order]
    for j, color in enumerate(bar_colors):
        ax_bar.add_patch(plt.Rectangle((j, 0), 1, 1, color=color))
    ax_bar.set_xlim(0, n_features)
    ax_bar.set_ylim(0, 1)
    ax_bar.axis("off")
    ax_bar.set_title("Module colours", loc="left", fontsize=8)

    fig_dend.tight_layout()
    fig_dend.savefig(os.path.join(wgcna_dir, "dendrogram_modules.pdf"), bbox_inches="tight")
    plt.close(fig_dend)
    log.info("WGCNA: Saved dendrogram_modules.pdf")

    # ── Step 13: Build node table ─────────────────────────────────────────────
    group_labels_str = [
        f"module_{l}" if l != 0 else "grey"
        for l in module_labels
    ]

    all_prefixes = [ds.dataset_name + "_" for ds in (datasets or [])]
    present_prefixes = [p for p in all_prefixes if any(f.startswith(p) for f in feature_ids)]
    color_map, shape_map = _make_prefix_maps(present_prefixes)

    def _get_color(fid):
        for p in present_prefixes:
            if fid.startswith(p):
                return color_map.get(p, "gray")
        return "gray"

    def _get_shape(fid):
        for p in present_prefixes:
            if fid.startswith(p):
                return shape_map.get(p, "circle")
        return "circle"

    node_table = pd.DataFrame({
        "group": group_labels_str,
        "datatype_color": [_get_color(f) for f in feature_ids],
        "datatype_shape": [_get_shape(f) for f in feature_ids],
        "kIN": kin_values,
        "wgcna_module": group_labels_str,
    }, index=feature_ids)
    node_table.index.name = "node_id"

    # Merge kME columns
    node_table = node_table.join(kme_df, how="left")

    # Merge annotation columns if provided
    if annotation_df is not None and not annotation_df.empty:
        ann = annotation_df.copy()
        if "feature_id" in ann.columns:
            ann = ann.set_index("feature_id")
        ann_cols = [c for c in ann.columns if c not in node_table.columns]
        node_table = node_table.join(ann[ann_cols], how="left")

    n_groups = node_table["group"].nunique()
    log.info(f"WGCNA: {n_groups} groups (including grey) across {len(node_table)} features.")

    write_integration_file(
        data=node_table,
        output_dir=output_dir,
        filename=output_filenames["node_table"],
        indexing=True,
        index_label="node_id",
    )
    empty_edge_table = pd.DataFrame(columns=["source", "target", "weight"])
    write_integration_file(
        data=empty_edge_table,
        output_dir=output_dir,
        filename=output_filenames["edge_table"],
        indexing=True,
        index_label="edge_index",
    )

    return node_table, empty_edge_table


def group_features(
    data: pd.DataFrame,
    method: str,
    method_params: Dict,
    output_dir: str,
    output_filenames: Dict[str, str],
    datasets: List,
    annotation_df: Optional[pd.DataFrame],
    integrated_data: pd.DataFrame,
    integrated_metadata: pd.DataFrame,
    feature_correlation_table: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Unified dispatcher that routes to the correct feature-grouping function.

    Parameters
    ----------
    data : pd.DataFrame
        Feature matrix (features x samples or features x contrasts).
    method : str
        One of ``"network_modules"``, ``"hierarchical_clustering"``,
        ``"hdbscan"``, ``"nmf"``, ``"leiden_knn"``, ``"wgcna"``.
    method_params : Dict
        ``feature_grouping.params`` from the config. ``seed`` (default 0) is
        shared by the randomised methods (network_modules, nmf, leiden_knn).
    output_dir : str
        Directory to write output files.
    output_filenames : Dict[str, str]
        Dict with keys ``"node_table"`` and ``"edge_table"``.
    datasets : List
        List of dataset objects with a ``.dataset_name`` attribute.
    annotation_df : pd.DataFrame, optional
        Feature annotation table.
    integrated_data : pd.DataFrame
        Full integrated data matrix (passed through for API consistency).
    integrated_metadata : pd.DataFrame
        Integrated metadata (passed through for API consistency).
    feature_correlation_table : pd.DataFrame, optional
        Pre-computed correlation table required when method="network_modules".

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (node_table, edge_table) produced by the selected grouping method.

    Raises
    ------
    ValueError
        If an unknown method name is supplied.
    """
    if method == "network_modules":
        node_table, edge_table = plot_correlation_network(
            corr_table=feature_correlation_table,
            integrated_data=integrated_data,
            integrated_metadata=integrated_metadata,
            output_dir=output_dir,
            output_filenames=output_filenames,
            datasets=datasets,
            annotation_df=annotation_df,
            submodule_mode=method_params.get('submodule_mode', 'louvain'),
            module_resolution=method_params.get('resolution', 1.0),
            max_module_size=method_params.get('max_module_size', 400),
            seed=method_params.get('seed', 0),
            network_layout=method_params.get('network_layout', None),
            show_network_plot=method_params.get('show_network_plot', False),
        )
        # Add 'group' column as alias for 'submodule' (plot_correlation_network
        # already does this, but guard here for safety)
        if 'submodule' in node_table.columns and 'group' not in node_table.columns:
            node_table['group'] = node_table['submodule']
        return node_table, edge_table

    elif method == "hierarchical_clustering":
        return group_features_hierarchical(
            data=data,
            distance_metric=method_params.get('distance_metric', 'correlation'),
            linkage_method=method_params.get('linkage_method', 'average'),
            height_cutoff=method_params.get('height_cutoff', 0.3),
            output_dir=output_dir,
            output_filenames=output_filenames,
            datasets=datasets,
            annotation_df=annotation_df,
            integrated_data=integrated_data,
            integrated_metadata=integrated_metadata,
        )

    elif method == "hdbscan":
        return group_features_hdbscan(
            data=data,
            metric=method_params.get('metric', 'euclidean'),
            min_cluster_size=method_params.get('min_cluster_size', 5),
            min_samples=method_params.get('min_samples', 3),
            output_dir=output_dir,
            output_filenames=output_filenames,
            datasets=datasets,
            annotation_df=annotation_df,
            integrated_data=integrated_data,
            integrated_metadata=integrated_metadata,
        )

    elif method == "nmf":
        return group_features_nmf(
            data=data,
            k_min=method_params.get('k_min', 2),
            k_max=method_params.get('k_max', 30),
            n_runs=method_params.get('n_runs', 3),
            max_iter=method_params.get('max_iter', 500),
            seed=method_params.get('seed', 0),
            output_dir=output_dir,
            output_filenames=output_filenames,
            datasets=datasets,
            annotation_df=annotation_df,
            integrated_data=integrated_data,
            integrated_metadata=integrated_metadata,
        )

    elif method == "leiden_knn":
        return group_features_leiden_knn(
            data=data,
            n_neighbors=method_params.get('n_neighbors', 15),
            resolution_min=method_params.get('resolution_min', 0.1),
            resolution_max=method_params.get('resolution_max', 2.0),
            resolution_steps=method_params.get('resolution_steps', 20),
            seed=method_params.get('seed', 0),
            output_dir=output_dir,
            output_filenames=output_filenames,
            datasets=datasets,
            annotation_df=annotation_df,
            integrated_data=integrated_data,
            integrated_metadata=integrated_metadata,
        )

    elif method == "wgcna":
        return group_features_wgcna(
            data=data,
            power_range=method_params.get('power_range', None),
            power=method_params.get('power', None),
            r2_threshold=method_params.get('r2_threshold', 0.85),
            signed=method_params.get('signed', True),
            min_module_size=method_params.get('min_module_size', 30),
            merge_cut_height=method_params.get('merge_cut_height', 0.25),
            deep_split=method_params.get('deep_split', 2),
            output_dir=output_dir,
            output_filenames=output_filenames,
            datasets=datasets,
            annotation_df=annotation_df,
            integrated_data=integrated_data,
            integrated_metadata=integrated_metadata,
        )

    else:
        raise ValueError(
            f"Unknown feature_grouping method '{method}'. "
            "Choose from: network_modules, hierarchical_clustering, hdbscan, nmf, leiden_knn, wgcna"
        )


def display_existing_network(
    graph_file: str,
    node_table: pd.DataFrame,
    edge_table: pd.DataFrame,
    network_layout: str = None
) -> None:
    """
    Display an existing network visualization from saved files.
    
    Parameters
    ----------
    graph_file : str
        Path to the saved GraphML file (not used, kept for compatibility)
    node_table : pd.DataFrame
        Node table DataFrame with node attributes
    edge_table : pd.DataFrame
        Edge table DataFrame with edge information
    network_layout : str, optional
        Layout algorithm for the interactive plot
    """
    
    try:
        # Clean up the edge table - remove any unnamed or meaningless index columns
        edge_df = edge_table.copy()
        
        # Remove unnamed index columns (columns that start with 'Unnamed:')
        unnamed_cols = [col for col in edge_df.columns if str(col).startswith('Unnamed:')]
        if unnamed_cols:
            edge_df = edge_df.drop(columns=unnamed_cols)
            log.info(f"Removed unnamed index columns: {unnamed_cols}")
        
        # Check for and remove meaningless index columns (integer sequences starting from 0)
        index_like_cols = []
        for col in edge_df.columns:
            # Check if column name suggests it's an index
            if any(keyword in str(col).lower() for keyword in ['index', 'idx', '_id']) and col not in ['source', 'target']:
                # Check if it's just a sequence of integers starting from 0
                try:
                    col_values = edge_df[col].dropna()
                    if (col_values.dtype in ['int64', 'int32'] and 
                        len(col_values) > 0 and 
                        col_values.min() == 0 and 
                        col_values.max() == len(col_values) - 1 and
                        len(col_values.unique()) == len(col_values)):  # All unique values
                        index_like_cols.append(col)
                except:
                    continue
        
        if index_like_cols:
            edge_df = edge_df.drop(columns=index_like_cols)
            log.info(f"Removed meaningless index columns: {index_like_cols}")
        
        # Now the edge table should have exactly the columns we expect: source, target, weight
        expected_cols = ['source', 'target', 'weight']
        if not all(col in edge_df.columns for col in expected_cols[:2]):  # at least source and target
            log.error(f"Edge table missing required columns. Expected at least 'source' and 'target', got: {edge_df.columns.tolist()}")
            raise ValueError("Edge table must have 'source' and 'target' columns")
        
        # Get edge attribute columns (everything except source and target)
        edge_attr_cols = [col for col in edge_df.columns if col not in ['source', 'target']]
        
        # Create graph from edge list
        if edge_attr_cols:
            G = nx.from_pandas_edgelist(
                edge_df, 
                source='source', 
                target='target', 
                edge_attr=edge_attr_cols
            )
        else:
            G = nx.from_pandas_edgelist(
                edge_df, 
                source='source', 
                target='target'
            )
        
        log.info(f"Created graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
        
        # Add all node attributes from node_table
        for node_id, row in node_table.iterrows():
            if node_id in G.nodes():
                # Add all attributes from the row to the node
                for col, value in row.items():
                    G.nodes[node_id][col] = value
        
        # Determine color attribute based on whether submodule info exists
        if 'submodule_color' in node_table.columns and not node_table['submodule_color'].isna().all():
            color_attr = "submodule_color"
        else:
            color_attr = "datatype_color"
        
        log.info("Rendering existing network visualization...")
        log.info("Pre-computing network layout...")
        
        # Create the interactive widget
        widget = _nx_to_plotly_widget(
            _display_graph(G),
            node_color_attr=color_attr,
            node_size_attr="node_size",
            layout=network_layout,
            seed=1111,
        )
        
        # Display the widget
        display(widget)
        
    except Exception as e:
        log.error(f"Error displaying existing network: {e}")
        log.info("Network files exist but could not be displayed. You may need to regenerate the network.")
        # Print debug info
        log.info(f"Original edge table columns: {edge_table.columns.tolist()}")
        log.info(f"Node table columns: {node_table.columns.tolist()}")
        log.info(f"Edge table head:\n{edge_table.head()}")
        raise e

def _display_graph(G: nx.Graph) -> nx.Graph:
    """``G`` with every node but at most ``MAX_DRAWN_EDGES`` edges, for plotting: every node's strongest
    edges first (``strongest_edges``). The groups and every table use all edges."""
    edges = nx.to_pandas_edgelist(G)
    if "weight" not in edges:
        edges["weight"] = 1.0
    keep = strongest_edges(edges[["source", "target", "weight"]])
    if len(keep) == len(edges):
        return G
    H = nx.Graph()
    H.add_nodes_from(G.nodes(data=True))
    H.add_weighted_edges_from(keep.itertuples(index=False, name=None))
    log.info(f"Drawing {len(keep):,} of {len(edges):,} edges (every feature's strongest edges first); "
             "the groups use all edges.")
    return H


def _nx_to_plotly_widget(
    G,
    node_color_attr="submodule_color",
    node_size_attr="node_size",
    node_shape_attr="datatype_shape",
    layout=None,
    seed=1111,
):
    """
    Convert a NetworkX graph to a Plotly FigureWidget.

    Parameters
    ----------
    G : networkx.Graph
        Graph to visualise.
    node_color_attr : str, optional
        Node attribute containing a CSS colour string.
    node_size_attr : str, optional
        Node attribute containing a numeric size (in pts).
    layout : {"spring","circular","kamada_kawai","random"}, optional
        Layout algorithm used to compute (x, y) coordinates.
    seed : int, optional
        Random seed for deterministic layouts (spring & random).

    Returns
    -------
    plotly.graph_objects.FigureWidget
        Interactive widget ready for display in JupyterLab.
    """
    # Compute node positions
    log.info(f"Using layout '{layout}' for interactive Plotly network.")
    if layout == "spring":
        pos = nx.spring_layout(G, seed=seed, k=10/np.sqrt(len(G.nodes())), weight="weight", iterations=100)
    elif layout == "bipartite":
        pos = nx.bipartite_layout(G, nodes=[n for n, d in G.nodes(data=True) if d.get("datatype_shape") == "circle"])
    elif layout == "fr":
        pos = nx.fruchterman_reingold_layout(G)
    elif layout == "pydot":
        pos = nx.nx_pydot.graphviz_layout(G, prog="dot")
    elif layout == "force":
        pos = nx.forceatlas2_layout(G, store_pos_as="pos")
    elif layout == "circular":
        pos = nx.circular_layout(G)
    elif layout == "pydot":
        H = nx.convert_node_labels_to_integers(G, label_attribute="node_label")
        pos = nx.nx_pydot.pydot_layout(H, prog="neato")
    elif layout == "kamada_kawai":
        pos = nx.kamada_kawai_layout(G)
    elif layout == "random":
        pos = nx.random_layout(G, seed=seed)
    else:
        raise ValueError(f"Unsupported layout `{layout}`")

    # Build edge trace WITH HOVER TEXT INCLUDING CORRELATION
    log.info("Building edge traces...")
    edge_x, edge_y = [], []
    edge_hover_text = []
    
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]
        
        # Get correlation weight from edge data
        edge_data = G.get_edge_data(u, v)
        correlation = edge_data.get('weight', 0.0) if edge_data else 0.0
        
        # Create hover text with correlation value
        edge_hover_text.append(f"{u} : {v} ({correlation:.3f})")
        # Add two more None entries to match the x/y coordinate structure
        edge_hover_text.extend([None, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        mode="lines",
        line=dict(width=1, color="#888"),
        hoverinfo="text",
        hovertext=edge_hover_text,
        showlegend=False,
    )

    # Build node trace (colour / size / hover text)
    log.info("Building node traces...")
    node_x, node_y, node_color, node_size, node_shape, hover_txt = [], [], [], [], [], []
    for n, data in G.nodes(data=True):
        x, y = pos[n]
        node_x.append(x)
        node_y.append(y)
        node_color.append(data.get(node_color_attr, "#1f78b4"))
        node_shape.append(data.get(node_shape_attr, "Circle"))
        node_size.append(data.get(node_size_attr, 10))

        # Build hover text with node annotation
        hover_parts = [str(n)]
        
        # Add submodule if present
        submodule = data.get("submodule", None)
        if submodule:
            hover_parts.append(f"{submodule.replace('_','')}")
        
        # Determine which annotation to show based on node prefix
        annotation_text = "Unassigned_Annotation"
        display_text = "Unassigned_Name"
        
        # Check for metabolomics compound annotation and name
        if str(n).startswith('mx_'):
            mx_compound_name = data.get("mx_Compound_Name", "Unassigned")
            mx_display_name = data.get('mx_display_name', "Unassigned")
            if mx_compound_name != "Unassigned":
                annotation_text = mx_compound_name
            if mx_display_name != "Unassigned":
                display_text = mx_display_name

        # Check for transcriptomics / proteomics annotation and name
        elif str(n).startswith(('tx_', 'px_')):
            ds_prefix = str(n)[:2]
            tx_go_acc = data.get(f"{ds_prefix}_go_acc", "Unassigned")
            tx_display_name = data.get(f"{ds_prefix}_display_name", "Unassigned")
            if tx_go_acc != "Unassigned":
                annotation_text = tx_go_acc
            if tx_display_name != "Unassigned":
                display_text = tx_display_name
        
        # Add annotation to hover text
        hover_parts.append(f"{annotation_text}")
        hover_parts.append(f"{display_text}")
        hover_txt.append("<br>".join(hover_parts))
    
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers",
        marker=dict(
            size=node_size,
            color=node_color,
            symbol=node_shape,
            opacity=0.9,
            line=dict(width=1, color="#222"),
        ),
        hoverinfo="text",
        text=hover_txt,
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
        customdata=list(G.nodes()),
    )

    # Assemble figure widget
    log.info("Assembling network widget...")
    fig = go.FigureWidget(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            title="Network graph (interactive)",
            title_x=0.5,
            showlegend=False,
            hovermode="closest",
            margin=dict(l=20, r=20, t=40, b=20),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=900,
            width=900,
            clickmode="event+select",
        ),
    )
    return fig

def _annotate_and_save_submodules(
    submodules: List[Tuple[str, nx.Graph]],
    main_graph: nx.Graph,
    output_filenames: Dict[str, str],
    integrated_data: pd.DataFrame,
    metadata: pd.DataFrame,
    save_plots: bool = True,
) -> None:
    """
    - Annotates every node in ``main_graph`` with ``submodule`` and its color.
    - Writes each submodule as its own GraphML + node/edge CSV.
    - (Optionally) draws a violin-strip plot of the *mean* abundance of all
      members of the submodule across the group variable in ``metadata``.
    """
    # colors for submodules (shuffle for visual separation)
    n_mod = len(submodules)
    sub_cols = cm.viridis(np.linspace(0, 1, n_mod))
    sub_hex = [to_hex(c) for c in sub_cols]
    random.shuffle(sub_hex)

    sub_path = output_filenames.get("submodule_path", "submodules")
    os.makedirs(sub_path, exist_ok=True)

    graph_name = os.path.basename(output_filenames["graph"]).replace(".graphml", "")

    for idx, (mod_name, sub_g) in enumerate(submodules, start=1):
        # annotate nodes in main_graph and subgraph
        col = sub_hex[(idx - 1) % len(sub_hex)]
        for n in sub_g.nodes():
            main_graph.nodes[n]["submodule"] = mod_name
            main_graph.nodes[n]["submodule_color"] = col
            sub_g.nodes[n]["submodule"] = mod_name
            sub_g.nodes[n]["submodule_color"] = col

        # write submodule files
        subgraph_file = f"{sub_path}/{graph_name}_submodule{idx}.graphml"
        nx.write_graphml(sub_g, subgraph_file)

        node_tbl = pd.DataFrame.from_dict(dict(sub_g.nodes(data=True)), orient="index")
        edge_tbl = nx.to_pandas_edgelist(sub_g)
        node_tbl.to_csv(f"{sub_path}/{graph_name}_submodule{idx}_nodes.csv")
        edge_tbl.to_csv(f"{sub_path}/{graph_name}_submodule{idx}_edges.csv")

        # abundance plot
        if save_plots:
            # mean abundance of all members of the submodule per sample
            members = list(sub_g.nodes())
            # intersect with integrated_data columns (some nodes might have been filtered out)
            members = [m for m in members if m in integrated_data.columns]
            if not members:
                continue
            mean_abund = integrated_data[members].mean(axis=1).rename("abundance")
            plot_df = pd.concat([mean_abund, metadata], axis=1, join="inner")
            plt.figure(figsize=(10, 6))
            sns.violinplot(
                x="group", y="abundance", data=plot_df,
                inner=None, palette="viridis"
            )
            sns.stripplot(
                x="group", y="abundance", data=plot_df,
                color="k", alpha=0.5, size=3
            )
            plt.title(f"Mean abundance of {mod_name}")
            plt.xlabel("group")
            plt.ylabel("mean abundance")
            plt.tight_layout()
            plt.savefig(
                f"{sub_path}/{graph_name}_submodule{idx}_abundance.pdf",
                dpi=300,
            )
            plt.close()

def normalize_mx_config_values(value, field_name: str) -> list[str]:
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list):
        values = value
    else:
        raise ValueError(f"datasets.mx.{field_name} must be a string or a non-empty list.")
    if not values or any(not isinstance(item, str) or not item.strip() for item in values):
        raise ValueError(f"datasets.mx.{field_name} must contain non-empty strings.")
    values = [item.strip() for item in values]
    if field_name == "chromatography" and any(
        item.casefold() == "multichromatography" for item in values
    ):
        raise ValueError(
            "Use one chromatography folder name or a list of folder names in "
            "datasets.mx.chromatography; 'multichromatography' is not a folder."
        )
    if len({item.casefold() for item in values}) != len(values):
        raise ValueError(f"datasets.mx.{field_name} must not contain duplicates.")
    return values


def normalize_mx_polarities(value) -> list[str]:
    values = normalize_mx_config_values(value, "polarity")
    polarity_aliases = {
        "pos": "POS",
        "positive": "POS",
        "neg": "NEG",
        "negative": "NEG",
    }
    normalized = []
    for polarity in values:
        key = polarity.casefold()
        if key == "multipolarity":
            normalized.extend(["POS", "NEG"])
        elif key in polarity_aliases:
            normalized.append(polarity_aliases[key])
        else:
            raise ValueError(
                f"Unrecognized MX polarity '{polarity}'. Use POS, NEG, or a list of them."
            )
    if len(set(normalized)) != len(normalized):
        raise ValueError("datasets.mx.polarity must not contain duplicate polarities.")
    return normalized


MX_FEATURE_INFO_COLUMNS = {"row m/z": "mz", "row retention time": "rt"}

# Result files of each MX method (datasets.mx.method), under raw_data/<mx dataset_dir>/<method>/:
#   standard          <chromatography>/**/*_<positive|negative>_peak-height-filtered-3x-exctrl.csv
#                     and <chromatography>/**/*library-results.tsv (GNPS2 FBMN), polarity in the file name
#   everything_bagel  <chromatography>/<POS|NEG>/ with the files below, as named in the GNPS2 task
#                     (nf_output/feature_finding/feature_finding_results/ and nf_output/feature_library_search/),
#                     optionally with the task-ID prefix of a GNPS2 file download (<task id>-aligned_features.csv)
EVERYTHING_BAGEL_QUANT_FILE = "aligned_features.csv"
EVERYTHING_BAGEL_LIBRARY_FILE = "merged_feature_library_search_results.tsv"
EVERYTHING_BAGEL_NETWORK_FILE = "filtered_pairs.tsv"        # nf_output/networking/filtered_pairs.tsv
EVERYTHING_BAGEL_FORMULA_FILE = "formula_consensus.tsv"     # nf_output/formula_prediction/formula_consensus.tsv
STANDARD_NETWORK_SUFFIX = "filtered_pairs.tsv"              # standard: <CHROM>/**/*_<positive|negative>_filtered_pairs.tsv
MX_NETWORK_COLUMNS = ("source", "target", "cosine")
MX_FORMULA_COLUMNS = ("predicted_formula", "formula_source")
_FILE_POLARITY = {"POS": "positive", "NEG": "negative"}

# Extraction-control filter for everything_bagel tables (datasets.mx.blank_filter). It is the rule
# JGI applies to the standard "filtered-3x-exctrl" tables: keep a feature that elutes inside the
# chromatography's retention-time window (minutes) and whose highest sample value exceeds
# min_fold x its highest extraction-control value. enabled: false keeps every feature; a null
# min_fold or rt_window skips that part. rt_window is keyed by chromatography folder name.
MX_BLANK_FILTER_DEFAULTS = {
    "enabled": True,
    "blank_pattern": "ExCtrl",
    "min_fold": 3,
    "rt_window": {"HILIC": [0.8, 17.5], "C18": [0.5, 10.0]},
}


def blank_filter_settings(blank_filter: Optional[dict]) -> dict:
    """``datasets.mx.blank_filter`` merged with ``MX_BLANK_FILTER_DEFAULTS`` and checked.

    A configured ``rt_window`` replaces the default windows. In the result, ``rt_window`` is
    None or ``{chromatography (casefolded): (start, end) or None}``.
    """
    settings = {**MX_BLANK_FILTER_DEFAULTS, **(blank_filter or {})}
    unknown = sorted(set(settings) - set(MX_BLANK_FILTER_DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown key(s) {unknown} in datasets.mx.blank_filter; "
                         f"allowed: {sorted(MX_BLANK_FILTER_DEFAULTS)}.")
    if not isinstance(settings["enabled"], bool):
        raise ValueError(f"datasets.mx.blank_filter.enabled must be true or false, not {settings['enabled']!r}.")
    pattern = settings["blank_pattern"]
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError(f"datasets.mx.blank_filter.blank_pattern must be a non-empty string, not {pattern!r}.")
    settings["blank_pattern"] = pattern.strip()
    fold = settings["min_fold"]
    if fold is not None and (isinstance(fold, bool) or not isinstance(fold, (int, float)) or fold <= 0):
        raise ValueError(f"datasets.mx.blank_filter.min_fold must be a positive number or null, not {fold!r}.")
    windows = settings["rt_window"]
    if windows is not None:
        if not isinstance(windows, dict):
            raise ValueError("datasets.mx.blank_filter.rt_window must map chromatography folder names to "
                             f"[start, end] in minutes (or be null), not {windows!r}.")
        checked = {}
        for chrom, window in windows.items():
            if window is not None:
                ok = (isinstance(window, (list, tuple)) and len(window) == 2
                      and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in window)
                      and window[0] < window[1])
                if not ok:
                    raise ValueError(f"datasets.mx.blank_filter.rt_window.{chrom} must be [start, end] in "
                                     f"minutes with start < end, or null; got {window!r}.")
                window = (float(window[0]), float(window[1]))
            checked[str(chrom).casefold()] = window
        settings["rt_window"] = checked
    return settings


def blank_filter_mask(quant: pd.DataFrame, rt: pd.Series, chromatography: str, settings: dict,
                      label: str = "") -> pd.Series:
    """Features of one peak table that pass the extraction-control filter (``blank_filter_settings``).

    ``quant``: one numeric column per sample (extraction controls included); ``rt``: retention
    time in minutes, same index. Extraction controls are the columns whose name contains
    ``blank_pattern`` (case-insensitive); every other column counts as a sample.
    """
    keep = pd.Series(True, index=quant.index)
    if not settings["enabled"]:
        log.info(f"Blank filter{label}: disabled, keeping all {len(keep)} features.")
        return keep
    steps = []
    windows = settings["rt_window"]
    if windows is not None:
        key = chromatography.casefold()
        if key not in windows:
            log.warning(f"Blank filter{label}: datasets.mx.blank_filter.rt_window has no window for "
                        f"chromatography '{chromatography}'; no retention-time window is applied.")
        elif windows[key] is not None:
            start, end = windows[key]
            keep &= pd.to_numeric(rt, errors="coerce").between(start, end)
            steps.append(f"RT {start:g}-{end:g} min: {int(keep.sum())}")
    if settings["min_fold"] is not None:
        is_blank = quant.columns.str.contains(settings["blank_pattern"], case=False, regex=False)
        if not is_blank.any():
            raise ValueError(
                f"Blank filter{label}: no sample column contains '{settings['blank_pattern']}' "
                "(datasets.mx.blank_filter.blank_pattern), so the extraction-control filter cannot be applied. "
                "Set blank_pattern to the text that marks extraction controls, or min_fold: null to skip it."
            )
        if is_blank.all():
            raise ValueError(f"Blank filter{label}: every sample column matches "
                             f"'{settings['blank_pattern']}'; no samples are left.")
        blank_max = quant.loc[:, is_blank].max(axis=1)
        sample_max = quant.loc[:, ~is_blank].max(axis=1)
        keep &= sample_max > settings["min_fold"] * blank_max
        steps.append(f"> {settings['min_fold']:g}x max of {int(is_blank.sum())} extraction controls: {int(keep.sum())}")
    log.info(f"Blank filter{label}: {len(keep)} features"
             + ("".join(f" -> {s}" for s in steps) if steps else " (no checks configured)"))
    return keep


def _mx_feature_ids(ids: pd.Series, chrom: str, polarity_code: str, multigroup: bool) -> pd.Series:
    """Feature IDs from GNPS row IDs: ``mx_<row ID>``, suffixed ``_<chromatography>_<polarity>`` when
    several combinations are configured. Non-numeric IDs are kept as they are (before the suffix)."""
    if pd.api.types.is_numeric_dtype(ids):
        ids = "mx_" + ids.astype(str)
    ids = ids.astype(str)
    return ids + f"_{chrom.lower()}_{polarity_code.lower()}" if multigroup else ids


def _mx_polarity_dir(input_dir: str, chrom: str, polarity_code: str) -> Optional[Path]:
    """``<input_dir>/<chrom>/<POS|NEG>`` (folder name matched case-insensitively), or None."""
    chrom_dir = Path(os.path.expanduser(input_dir)) / chrom
    if not chrom_dir.is_dir():
        return None
    matches = [p for p in chrom_dir.iterdir() if p.is_dir() and p.name.casefold() == polarity_code.casefold()]
    if len(matches) > 1:
        raise ValueError(f"Several polarity folders for {polarity_code} in {chrom_dir}: {[p.name for p in matches]}.")
    return matches[0] if matches else None


def _everything_bagel_file(pol_dir: Optional[Path], name: str) -> Optional[Path]:
    """The Everything Bagel result ``name`` in ``pol_dir``: named as in the GNPS2 task or with the
    task-ID prefix of a GNPS2 file download (``<task id>-<name>``). Several matches are an error."""
    if pol_dir is None:
        return None
    found = sorted(p for p in pol_dir.iterdir() if p.is_file() and (p.name == name or p.name.endswith(f"-{name}")))
    if len(found) > 1:
        raise ValueError(f"Several {name} files in {pol_dir}: {[p.name for p in found]}. Keep one.")
    return found[0] if found else None


def _mx_quant_files(input_dir: str, chrom: str, polarity_code: str, method: str) -> tuple[list[str], str]:
    """Quant tables of one chromatography/polarity, and the pattern searched (for messages)."""
    if method == "everything_bagel":
        pattern = str(Path(input_dir) / chrom / polarity_code / f"[<task id>-]{EVERYTHING_BAGEL_QUANT_FILE}")
        path = _everything_bagel_file(_mx_polarity_dir(input_dir, chrom, polarity_code), EVERYTHING_BAGEL_QUANT_FILE)
        return ([str(path)] if path is not None else []), pattern
    suffix = f"_{_FILE_POLARITY[polarity_code]}_peak-height-filtered-3x-exctrl.csv"
    pattern = str(Path(input_dir) / chrom / "**" / f"*{suffix}")
    return sorted(glob.glob(os.path.expanduser(pattern), recursive=True)), pattern


def _check_adduct_polarity(adducts: pd.Series, polarity_code: str, path: str) -> None:
    """Everything Bagel adducts end in the charge sign (``[M-H]1-``); most must match the folder's polarity."""
    signs = adducts.dropna().astype(str).str.strip().str[-1]
    signs = signs[signs.isin(["+", "-"])]
    if signs.empty:
        return
    expected = "+" if polarity_code == "POS" else "-"
    if (signs == expected).mean() < 0.5:
        raise ValueError(
            f"{path} sits in a {polarity_code} folder, but {int((signs != expected).sum())} of its "
            f"{len(signs)} adducts have charge '{'-' if expected == '+' else '+'}'. Move it to the "
            "folder of its polarity."
        )


def _read_everything_bagel_quant(path: str, chrom: str, polarity_code: str, blank_filter: dict) -> pd.DataFrame:
    """Everything Bagel ``aligned_features.csv`` as a standard-shaped peak table.

    Keeps the monoisotopic (M+0) features that pass the extraction-control filter, with
    ``row ID``, ``row m/z``, ``row retention time`` and one peak-area column per sample
    (named after the sample file, ``.mzML`` and `` Peak area`` removed).
    """
    table = pd.read_csv(path)
    required = ["row ID", *MX_FEATURE_INFO_COLUMNS, "isotope", "adduct"]
    missing = [c for c in required if c not in table.columns]
    if missing:
        raise ValueError(f"Everything Bagel table {path} is missing column(s) {missing}.")
    area_cols = [c for c in table.columns if c.endswith(" Peak area")]
    if not area_cols:
        raise ValueError(f"Everything Bagel table {path} has no '<sample> Peak area' columns.")
    _check_adduct_polarity(table["adduct"], polarity_code, path)
    label = f" ({chrom} {polarity_code})"
    isotope = table["isotope"].astype("string").str.strip()
    mono = isotope.isna() | isotope.isin(["", "M+0"])
    log.info(f"Everything Bagel{label}: {len(table)} features, {int(mono.sum())} monoisotopic (M+0); "
             f"{int((~mono).sum())} isotope features dropped.")
    table = table[mono]
    quant = table[area_cols].apply(pd.to_numeric, errors="coerce")
    keep = blank_filter_mask(quant, table["row retention time"], chrom, blank_filter, label)
    table = table.loc[keep, ["row ID", *MX_FEATURE_INFO_COLUMNS, *area_cols]]
    table.columns = [c.removesuffix(" Peak area") for c in table.columns]
    return table


def _read_mx_peak_tables(
    input_dir: str,
    chromatography,
    polarity,
    method: str = prep.DEFAULT_MX_METHOD,
    blank_filter: Optional[dict] = None,
) -> list[pd.DataFrame]:
    """
    Read every configured MX peak table (one per chromatography/polarity file) of one method.

    Each returned table has ``CompoundID`` (feature ID; ``mx_<row ID>``, suffixed with
    ``_<chromatography>_<polarity>`` when several combinations are configured), the
    feature's ``mz`` and ``rt`` (from ``row m/z`` / ``row retention time``), and one
    column per sample. ``standard`` tables are used as supplied (JGI already filtered them);
    ``everything_bagel`` tables are reduced to monoisotopic features that pass ``blank_filter``.
    """
    prep._check_choice(method, prep.MX_METHODS, "datasets.mx.method")
    blank = blank_filter_settings(blank_filter) if method == "everything_bagel" else None
    chromatographies = normalize_mx_config_values(chromatography, "chromatography")
    polarities = normalize_mx_polarities(polarity)
    multigroup = len(chromatographies) > 1 or len(polarities) > 1
    tables = []
    for chrom in chromatographies:
        for polarity_code in polarities:
            files, pattern = _mx_quant_files(input_dir, chrom, polarity_code, method)
            if not files:
                log.warning(
                    "No MX data files found for chromatography=%s, polarity=%s "
                    "matching %s.",
                    chrom, polarity_code, pattern,
                )
                continue

            for mx_data_file in files:
                if method == "everything_bagel":
                    mx_data = _read_everything_bagel_quant(mx_data_file, chrom, polarity_code, blank)
                else:
                    mx_data = pd.read_csv(mx_data_file)
                    mx_data.columns = mx_data.columns.str.replace(" Peak height", "")
                mx_data.columns = mx_data.columns.str.replace(".mzML", "")
                mx_data = mx_data.rename(columns={mx_data.columns[0]: "CompoundID"})
                missing = [c for c in MX_FEATURE_INFO_COLUMNS if c not in mx_data.columns]
                if missing:
                    raise ValueError(f"MX peak table {mx_data_file} is missing column(s) {missing}.")
                mx_data = mx_data.rename(columns=MX_FEATURE_INFO_COLUMNS)
                mx_data = mx_data.drop(
                    columns=[col for col in mx_data.columns if "Unnamed" in col]
                )
                mx_data["CompoundID"] = _mx_feature_ids(mx_data["CompoundID"], chrom, polarity_code, multigroup)
                tables.append(mx_data)
    return tables


def get_mx_data(
    input_dir: str,
    output_dir: str,
    output_filename: str,
    chromatography,
    polarity,
    method: str = prep.DEFAULT_MX_METHOD,
    blank_filter: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Load the MX data matrix of one method (``_read_mx_peak_tables``).

    The feature m/z and retention time are not part of the data matrix; they are read
    by ``get_mx_feature_info`` into the annotation table (``mz``/``rt``).

    Args:
        input_dir (str): The method's input directory (``raw_data/<mx dataset_dir>/<method>``).
        output_dir (str): MX data directory.
        output_filename (str): Output filename for MX data.
        chromatography (str or list[str]): Configured chromatography folder(s).
        polarity (str or list[str]): Configured polarity or polarities (POS/NEG).
        method (str): ``datasets.mx.method`` (``prep.MX_METHODS``).
        blank_filter (dict): ``datasets.mx.blank_filter`` (everything_bagel only).

    Returns:
        pd.DataFrame: MX data matrix (``CompoundID`` + one column per sample).
    """

    chromatographies = normalize_mx_config_values(chromatography, "chromatography")
    polarities = normalize_mx_polarities(polarity)
    datasets = [
        table.drop(columns=list(MX_FEATURE_INFO_COLUMNS.values()))
        for table in _read_mx_peak_tables(input_dir, chromatographies, polarities, method, blank_filter)
    ]

    if not datasets:
        raise FileNotFoundError(
            f"No MX result files found under {input_dir} for "
            f"chromatography={chromatographies} and polarity={polarities}."
        )

    mx_data = pd.concat(datasets, axis=0, ignore_index=True)
    write_integration_file(
        data=mx_data,
        output_dir=output_dir,
        filename=output_filename,
        indexing=False,
    )
    log.info(
        "MX data (%s, %s) loaded for chromatographies=%s and polarities=%s.",
        method, prep.MX_METHOD_QUANTITY[method], chromatographies, polarities,
    )
    return mx_data


def get_mx_feature_info(
    input_dir: str,
    chromatography,
    polarity,
    method: str = prep.DEFAULT_MX_METHOD,
    blank_filter: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Per-feature m/z and retention time from the same peak tables ``get_mx_data`` reads.

    Returns:
        pd.DataFrame: indexed by feature ID (``CompoundID``) with float columns ``mz``
        and ``rt``; empty when no peak table is found.
    """
    tables = _read_mx_peak_tables(input_dir, chromatography, polarity, method, blank_filter)
    cols = list(MX_FEATURE_INFO_COLUMNS.values())
    if not tables:
        return pd.DataFrame(columns=cols, dtype=float)
    info = pd.concat([t[["CompoundID", *cols]] for t in tables], ignore_index=True)
    info = info.drop_duplicates("CompoundID").set_index("CompoundID")
    return info.apply(pd.to_numeric, errors="coerce")


def get_tx_data(
    input_dir: str,
    output_dir: str,
    output_filename: str,
    type: str = "counts",
    overwrite: bool = False
) -> pd.DataFrame:
    """
    Load TX data from linked files.

    Args:
        input_dir (str): Directory containing TX data files.
        output_dir (str): TX data directory.
        type (str): Data type ('counts', etc.).
        overwrite (bool): Overwrite existing results.

    Returns:
        pd.DataFrame: TX data matrix.
    """

    tx_data_pattern = f"{input_dir}/{type}.csv"
    tx_data_files = glob.glob(os.path.expanduser(tx_data_pattern))
    tx_data_files_sep = ","
    
    if tx_data_files:
        if len(tx_data_files) > 1:
            log.info(f"Multiple TX data files found matching pattern {tx_data_pattern}.")
            log.info("Please specify the correct file.")
            return None
        tx_data_filename = tx_data_files[0]  # Assuming you want the first (and only) match
        tx_data = pd.read_csv(tx_data_filename, sep=tx_data_files_sep)
        identifier_column = tx_data.columns[0]
        
        # Add prefix 'tx_' if not already present
        tx_data[identifier_column] = tx_data[identifier_column].apply(
            lambda x: x if str(x).startswith('tx_') else f'tx_{x}'
        )
        
        log.info(f"TX data loaded from {tx_data_filename} and processing...")
        write_integration_file(data=tx_data, output_dir=output_dir, filename=output_filename, indexing=False)
        #display(tx_data.head())
        return tx_data
    else:
        log.warning(f"TX data file matching pattern {tx_data_pattern} not found.")
        return None
    
def get_px_data(
    input_dir: str,
    output_dir: str,
    output_filename: str,
    datatype: str = "peak-height",
) -> pd.DataFrame:
    """
    Load PX (proteomics) peak-height data from ``<input_dir>/<datatype>.csv``.

    Layout matches the other tables: first column is the feature (protein) ID, remaining
    columns are samples. Feature IDs are prefixed with ``px_`` when not already present.
    """
    px_files = glob.glob(os.path.expanduser(f"{input_dir}/{datatype}.csv"))
    if not px_files:
        log.warning(f"PX data file {input_dir}/{datatype}.csv not found.")
        return None
    px_data = pd.read_csv(px_files[0])
    identifier_column = px_data.columns[0]
    px_data[identifier_column] = px_data[identifier_column].apply(
        lambda x: x if str(x).startswith('px_') else f'px_{x}'
    )
    log.info(f"PX data loaded from {px_files[0]}")
    write_integration_file(data=px_data, output_dir=output_dir, filename=output_filename, indexing=False)
    return px_data


# ====================================
# Feature annotation functions
# ====================================

def _validate_annotation_gene_ids(annotation_df: pd.DataFrame, gff_quant_id: str, raw_data: pd.DataFrame, prefix: str = "tx") -> None:
    """
    Validate that gene IDs in annotation table match those in raw data.
    
    Args:
        annotation_df (pd.DataFrame): Annotation table with gff_annot_id column
        gff_quant_id (str): The GFF attribute used for quantification IDs
        raw_data (pd.DataFrame): Raw data with feature IDs in its first column
        prefix (str): Dataset prefix ("tx" or "px") applied to feature IDs
    """
    tag = f"{prefix}_"

    # If the prefix is used in raw data, ensure annotation gene IDs also have it
    if all(str(gid).startswith(tag) for gid in raw_data[gff_quant_id]):
        if not all(str(gid).startswith(tag) for gid in annotation_df[gff_quant_id]):
            annotation_df[gff_quant_id] = annotation_df[gff_quant_id].apply(lambda x: f'{tag}{x}')

    # Get gene IDs from both datasets
    raw_data_genes = set(raw_data[gff_quant_id].tolist())
    annotation_genes = set(annotation_df[gff_quant_id].tolist())
    
    # Calculate overlap statistics
    common_genes = raw_data_genes.intersection(annotation_genes)
    raw_only = raw_data_genes - annotation_genes
    annotation_only = annotation_genes - raw_data_genes
    
    # Log validation results
    log.info(f"Gene ID Validation Results:")
    log.info(f"  Raw data genes: {len(raw_data_genes)}")
    log.info(f"  Annotation genes: {len(annotation_genes)}")
    log.info(f"  Common genes: {len(common_genes)} ({len(common_genes)/len(raw_data_genes)*100:.1f}% of raw data)")
    
    # Warn if low overlap
    overlap_pct = len(common_genes) / len(raw_data_genes) * 100
    if overlap_pct < 50:
        log.warning(f"Low gene ID overlap ({overlap_pct:.1f}%) between raw data and annotations")
    if overlap_pct == 0:
        log.info("Raw data GeneIDs:")
        log.info(raw_data[gff_quant_id].tolist()[:10])
        log.info("Annotation IDs:")
        log.info(annotation_df[gff_quant_id].tolist()[:10])
        raise ValueError("No matching gene IDs found between raw data and annotations, something is wrong.")

GFF_COLUMNS = ["seqname", "source", "feature", "start", "end", "score", "strand", "frame", "attributes"]
GENE_COORDINATE_COLUMNS = ["gene_id", "seqid", "start", "end", "strand", "product", "name"]
# GFF products that carry no function ("hypothetical protein", ...): not used as names
PLACEHOLDER_PRODUCT_RE = re.compile(
    r"^\s*((conserved\s+)?(hypothetical|predicted|expressed|uncharacteri[sz]ed|unknown)(\s+protein)?"
    r"|protein\s+of\s+unknown\s+function)\s*$",
    re.IGNORECASE,
)


def read_gff(raw_dir: str, feature_type: Optional[str] = None, label: str = "") -> pd.DataFrame:
    """
    The ``*.gff3`` file of ``raw_dir`` as a flat table of the nine GFF3 columns (``GFF_COLUMNS``,
    all strings). With ``feature_type`` (column 3, e.g. ``gene``, ``mRNA``, ``CDS``) only those
    rows are kept. Empty (with a warning) when there is no ``*.gff3`` file; several files are
    an error.
    """
    files = sorted(glob.glob(os.path.join(raw_dir, "*.gff3")))
    if len(files) > 1:
        raise ValueError(f"Several *.gff3 files in {raw_dir}: {[os.path.basename(f) for f in files]}. "
                         "Keep one.")
    if not files:
        log.warning(f"{label}: no *.gff3 file in {raw_dir}; no GFF ID bridge and no genome context.")
        return pd.DataFrame(columns=GFF_COLUMNS)
    rows = []
    with open(files[0], "r") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 9:
                rows.append(fields[:9])
    gff = pd.DataFrame(rows, columns=GFF_COLUMNS)
    if feature_type:
        before = len(gff)
        gff = gff[gff["feature"] == feature_type].reset_index(drop=True)
        log.info(f"{label}: {os.path.basename(files[0])}: {len(gff)}/{before} rows of type '{feature_type}'.")
    else:
        log.info(f"{label}: {os.path.basename(files[0])}: {len(gff)} rows (no feature-type filter).")
    return gff


def gff_attribute(attributes: pd.Series, key: str) -> pd.Series:
    """The value of GFF3 attribute ``key`` in each attributes cell (URL-decoded, stripped), NaN where absent."""
    vals = attributes.astype(str).str.extract(rf"(?:^|;)\s*{re.escape(key)}=([^;]*)", expand=False).str.strip()
    vals = vals.where(vals != "")
    return vals.map(lambda v: unquote(v) if isinstance(v, str) else v)


def _validate_gff_attributes(gff_quant_id: str, gff_annot_id: str, gff_table: Optional[pd.DataFrame]) -> None:
    """When ``gff_quant_id`` differs from ``gff_annot_id`` the GFF bridges them: both attributes must
    occur in ``gff_table`` (``read_gff``). Nothing to check when they are the same."""
    if gff_quant_id == gff_annot_id:
        log.info(f"gff_quant_id == gff_annot_id ('{gff_quant_id}'); no GFF3 ID bridge needed.")
        return
    if gff_table is None or gff_table.empty:
        raise FileNotFoundError(
            f"gff_quant_id='{gff_quant_id}' differs from gff_annot_id='{gff_annot_id}', but there are no GFF3 "
            "rows to bridge them (no *.gff3 file, or none of gff_feature_type)."
        )
    missing = [k for k in dict.fromkeys((gff_quant_id, gff_annot_id))
               if gff_attribute(gff_table["attributes"], k).isna().all()]
    if missing:
        raise ValueError(f"GFF3 attribute(s) {missing} occur on no GFF3 row (of gff_feature_type). Check the "
                         "attribute names in column 9 (e.g. 'ID', 'locus_tag', 'Name').")
    log.info(f"GFF3 attributes '{gff_quant_id}' and '{gff_annot_id}' found.")


def gene_coordinates(gff_table: Optional[pd.DataFrame], gff_quant_id: str, prefix: str,
                     annotation_table: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    One row per gene of the GFF (the quantification ID ``gff_quant_id``), indexed by its
    feature ID (``<prefix>_<id>``), with ``GENE_COORDINATE_COLUMNS``:

    * ``seqid``, ``start`` (min), ``end`` (max; int64), ``strand`` ('.' when the gene's rows
      disagree): several rows of one gene (isoforms, exons) are merged.
    * ``product``: the ``product`` or ``product_name`` attribute; placeholders such as
      'hypothetical protein' count as missing.
    * ``name``: the gene's first ``annot.NAME_COLUMNS`` value in ``annotation_table`` (indexed
      by feature ID), else ``product``.

    Empty when ``gff_table`` is empty.
    """
    from tools import annotation_types as annot

    empty = pd.DataFrame(columns=GENE_COORDINATE_COLUMNS, index=pd.Index([], name="feature_id"))
    if gff_table is None or gff_table.empty:
        return empty
    attrs = gff_table["attributes"]
    product = gff_attribute(attrs, "product").fillna(gff_attribute(attrs, "product_name"))
    product = product.where(~product.fillna("").str.match(PLACEHOLDER_PRODUCT_RE))
    rows = pd.DataFrame({
        "gene_id": gff_attribute(attrs, gff_quant_id),
        "seqid": gff_table["seqname"].astype(str),
        "start": pd.to_numeric(gff_table["start"], errors="coerce"),
        "end": pd.to_numeric(gff_table["end"], errors="coerce"),
        "strand": gff_table["strand"].astype(str).str.strip(),
        "product": product,
    })
    ok = rows["gene_id"].notna() & rows["start"].notna() & rows["end"].notna()
    if (~ok).any():
        log.info(f"{int((~ok).sum())}/{len(rows)} GFF rows have no '{gff_quant_id}' or no coordinates; skipped.")
    rows = rows[ok]
    if rows.empty:
        log.warning(f"No GFF row carries '{gff_quant_id}'; no genome coordinates.")
        return empty
    g = rows.groupby("gene_id", sort=False)
    out = g.agg(seqid=("seqid", "first"), start=("start", "min"), end=("end", "max"),
                product=("product", "first"))
    n_seq = g["seqid"].nunique()
    if (n_seq > 1).any():
        log.warning(f"{int((n_seq > 1).sum())} genes span several sequences; their first sequence is used.")
    strand = g["strand"].first()
    mixed = g["strand"].nunique() > 1
    out["strand"] = strand.where(~mixed, ".")
    out["start"] = out["start"].astype("int64")
    out["end"] = out["end"].astype("int64")
    out = out.reset_index()
    out.index = pd.Index([gid if str(gid).startswith(f"{prefix}_") else f"{prefix}_{gid}" for gid in out["gene_id"]],
                         name="feature_id")
    names = pd.Series("", index=out.index, dtype=object)
    if annotation_table is not None and not annotation_table.empty:
        table = annotation_table.reindex(out.index)
        names = annot.first_names(table, annot.name_columns(table.columns))
    out["name"] = names.where(names != "", out["product"])
    log.info(f"Genome coordinates: {len(out)} genes on {out['seqid'].nunique()} sequences; "
             f"{int(out['product'].notna().sum())} with a GFF product, {int(out['name'].notna().sum())} named.")
    return out[GENE_COORDINATE_COLUMNS]


def _aggregate_annotation_rows(df: pd.DataFrame, key: str, join_unique: Callable) -> pd.DataFrame:
    """
    Collapse an annotation file to one row per ``key``.

    Explicit ID/name pairs (``annotation_types.EXPLICIT_ID_NAME_PAIRS``, e.g. goAcc/goName,
    iprId/iprDesc) are aggregated together: unique (ID, name) pairs sorted by ID, so the
    ';;'-joined names stay aligned with the ';;'-joined IDs. Every other column is
    aggregated independently with ``join_unique``.
    """
    from tools import annotation_types as annot

    pairs = [(i, n) for i, n, _ in annot.explicit_id_types(df.columns) if n is not None and i != key]
    paired = {c for pair in pairs for c in pair}
    other = [c for c in df.columns if c != key and c not in paired]
    keys = pd.Index(sorted(df[key].dropna().unique()), name=key)
    out = df.groupby(key)[other].agg(join_unique) if other else pd.DataFrame(index=keys)
    for id_col, name_col in pairs:
        sub = df[[key, id_col, name_col]].copy()
        sub[id_col] = sub[id_col].astype("string").str.strip()
        sub = sub[sub[id_col].notna() & (sub[id_col] != "")]
        sub[name_col] = sub[name_col].astype("string").str.strip().fillna("")
        sub = sub.drop_duplicates([key, id_col]).sort_values([key, id_col])
        grouped = sub.groupby(key)
        out[id_col] = grouped[id_col].agg(";;".join)
        out[name_col] = grouped[name_col].agg(";;".join)
    out = out.reindex(keys).fillna("")
    return out[[c for c in df.columns if c != key]].reset_index()


def _process_generic_annotations(
    raw_data_dir: str,
    gff_annot_id: str,
    gff_quant_id: str,
    gff_table: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Read all ``*_annotation_table.tsv`` files from ``raw_data_dir``, merge
    them on their first column (``gff_annot_id``), and optionally remap the
    ID column to ``gff_quant_id`` values via a GFF3 bridge scan.

    When ``gff_quant_id == gff_annot_id`` no GFF3 is needed.  When they
    differ, ``gff_table`` (``read_gff``) bridges ``annot_id -> quant_id``:
    unmapped rows are dropped and the annotation IDs of one gene (e.g. the
    isoforms of one ``Parent``) are merged into one row per gene. All columns
    from every annotation file are kept; no column selection or renaming is
    performed beyond the ID column.

    Args:
        raw_data_dir (str): Directory containing ``*_annotation_table.tsv``
            files and optionally a ``*.gff3`` file.
        gff_annot_id (str): GFF9 attribute whose values appear as the first
            column of the annotation files.  The first column of each file is
            renamed to this value if it does not already match.
        gff_quant_id (str): GFF9 attribute whose values appear as the first
            column of ``counts.csv`` / ``peak-height.csv``.  When this differs
            from ``gff_annot_id``, ``gff_table`` bridges the two and a
            ``gff_quant_id`` column is added.
        gff_table (pd.DataFrame, optional): GFF3 table (``read_gff``); required
            when the two IDs differ.

    Returns:
        pd.DataFrame: Merged annotation table with a ``gff_quant_id`` column
            (one row per gene when the IDs differ) and all
            annotation columns from every input file.  Returns an empty
            DataFrame with a ``gff_quant_id`` column when no annotation
            files are found.
    """

    def _join_unique(series: pd.Series) -> str:
        """Aggregate duplicate rows: join unique non-empty values with ';;'."""
        unique_vals = sorted({
            str(x).strip() for x in series.dropna()
            if str(x).strip() and str(x).strip().lower() not in ("nan", "none", "")
        })
        return ";;".join(unique_vals) if unique_vals else ""

    def _join_split_unique(series: pd.Series) -> str:
        """Merge already ';;'-joined cells: the unique non-empty values of all of them, ';;'-joined."""
        return _join_unique(pd.Series([v for x in series.dropna() for v in str(x).split(";;")], dtype=object))

    annotation_files = glob.glob(os.path.join(raw_data_dir, "*_annotation_table.tsv"))

    if not annotation_files:
        log.warning(f"No *_annotation_table.tsv files found in {raw_data_dir}")
        return pd.DataFrame(columns=[gff_annot_id])

    log.info(f"Found {len(annotation_files)} annotation file(s):")
    for f in annotation_files:
        log.info(f"  {os.path.basename(f)}")

    processed_dfs: List[pd.DataFrame] = []
    for file_path in annotation_files:
        try:
            # JGI portal tables write SQL NULL as '\N'
            df = pd.read_csv(file_path, sep="\t", low_memory=False, na_values=["\\N"])
        except Exception as exc:
            log.warning(f"  Could not read {os.path.basename(file_path)}: {exc}")
            continue

        if df.empty:
            log.warning(f"  Skipped {os.path.basename(file_path)}: file is empty")
            continue

        # Rename first column to gff_annot_id if it does not already match
        if df.columns[0] != gff_annot_id:
            log.info(
                f"  {os.path.basename(file_path)}: renaming first column "
                f"'{df.columns[0]}' -> '{gff_annot_id}'"
            )
            df = df.rename(columns={df.columns[0]: gff_annot_id})

        # Aggregate duplicate rows
        annot_cols = [c for c in df.columns if c != gff_annot_id]
        if annot_cols:
            df = _aggregate_annotation_rows(df, gff_annot_id, _join_unique)
        else:
            df = df[[gff_annot_id]].drop_duplicates()

        processed_dfs.append(df)
        log.info(f"  Processed {os.path.basename(file_path)}: {len(df)} rows")

    if not processed_dfs:
        log.warning("No valid annotation data found in any files")
        return pd.DataFrame(columns=[gff_annot_id])

    # Outer-merge all annotation DataFrames on gff_annot_id
    log.info(f"Merging {len(processed_dfs)} annotation DataFrames on '{gff_annot_id}'")
    merged_df = reduce(
        lambda left, right: pd.merge(left, right, on=gff_annot_id, how="outer"),
        processed_dfs,
    )
    # Fill NaN only in annotation columns — preserve the key column's original dtype
    # so that the annot_id -> quant_id map() lookup works correctly regardless of
    # whether the key column is int64 or object.
    annot_cols_only = [c for c in merged_df.columns if c != gff_annot_id]
    merged_df[annot_cols_only] = merged_df[annot_cols_only].fillna("")
    log.info(f"Merged annotation DataFrame contains unique feature rows: {len(merged_df[gff_annot_id].unique())}")

    # Build gff_annot_id -> gff_quant_id bridge from GFF3 when IDs differ.
    # Goal: add a gff_quant_id column to merged_df so that downstream joins
    # against the quant table (which uses gff_quant_id as its feature ID) work.
    ids_differ = gff_quant_id != gff_annot_id
    if ids_differ:
        log.info(
            f"gff_quant_id ('{gff_quant_id}') differs from gff_annot_id ('{gff_annot_id}'); "
            "building annot_id -> quant_id bridge from GFF3"
        )
        if gff_table is None or gff_table.empty:
            raise FileNotFoundError(
                f"gff_quant_id ('{gff_quant_id}') differs from gff_annot_id ('{gff_annot_id}') but there are "
                "no GFF3 rows to bridge them."
            )
        bridge = pd.DataFrame({"annot": gff_attribute(gff_table["attributes"], gff_annot_id),
                               "quant": gff_attribute(gff_table["attributes"], gff_quant_id)}).dropna()
        bridge = bridge.drop_duplicates()
        n_multi = int(bridge["annot"].duplicated().sum())
        if n_multi:
            log.warning(f"  {n_multi} '{gff_annot_id}' values sit on rows of several '{gff_quant_id}' values; "
                        "the first is used.")
        annot_to_quant = dict(zip(bridge["annot"][~bridge["annot"].duplicated()],
                                  bridge["quant"][~bridge["annot"].duplicated()]))
        log.info(f"  Bridge built: {len(annot_to_quant)} annot_id -> quant_id mappings")
        # Second column: the quant ID (e.g. ID=gene_1) next to the annotation ID (e.g. proteinId=16019)
        merged_df.insert(1, gff_quant_id, merged_df[gff_annot_id].astype(str).str.strip().map(annot_to_quant))
        mapped = merged_df[gff_quant_id].notna()
        log.info(f"  {int(mapped.sum())}/{len(merged_df)} annotation rows map to a {gff_quant_id} value; "
                 "the others are dropped.")
        merged_df = merged_df[mapped]
        # Several annotation IDs of one gene (e.g. isoform pacids of one Parent): one row per gene
        if merged_df[gff_quant_id].duplicated().any():
            n_rows = len(merged_df)
            merged_df = _aggregate_annotation_rows(merged_df.astype({gff_annot_id: str}), gff_quant_id,
                                                   _join_split_unique)
            merged_df = merged_df[[gff_annot_id, gff_quant_id] +
                                  [c for c in merged_df.columns if c not in (gff_annot_id, gff_quant_id)]]
            log.info(f"  {n_rows} annotation rows collapsed to {len(merged_df)} genes ('{gff_quant_id}').")
    else:
        log.info(
            f"gff_quant_id ('{gff_quant_id}') matches gff_annot_id ('{gff_annot_id}'); "
            "no ID bridge needed — downstream joins can use the existing key column directly"
        )

    log.info(
        f"Generic annotation merge complete: {len(merged_df)} rows, "
        f"{len(merged_df.columns)} columns"
    )
    return merged_df

# =============================================================================
# ModelSEED biochemistry: reactions, compounds, MetaCyc pathways, SEED subsystems
# =============================================================================
#
# The second shared cross-omic layer (next to KEGG). Every data type lands on ModelSEED
# reactions (rxn#####): genes/proteins through their EC numbers, metabolites through the
# reactions their compound (InChIKey -> cpd#####) takes part in. From the reaction the layer
# reaches MetaCyc pathways (the reactions' `pathways` field, pathway frames only) and SEED
# subsystems (ModelSEED_Subsystems.tsv). Obsolete reactions and compounds are never used:
# each has a live replacement that carries the same ECs and structure.

MODELSEED_RAW_URL = "https://raw.githubusercontent.com/ModelSEED/ModelSEEDDatabase/dev"
MODELSEED_SUBSYSTEMS_PATH = "Biochemistry/Pathways/ModelSEED_Subsystems.tsv"
MODELSEED_METACYC_PATHWAYS_PATH = "Scripts/Provenance/MetaCyc/MetaCyc_pathways.tsv"
# SEED subsystem classes that are not curated biological processes: experimental drafts and
# gene-neighbourhood clusters ('CBSS-...'); '-' holds unclassified clusters and COG groups.
SEED_SUBSYSTEM_EXCLUDED_CLASSES = frozenset({"Experimental Subsystems", "Clustering-based subsystems", "-"})

# Annotation levels written by add_modelseed_annotations (cf. KEGG_LEVELS)
MODELSEED_LEVELS = (
    {"col": "modelseed_reaction", "name_col": "modelseed_reaction_name"},
    {"col": "metacyc_pathway", "name_col": "metacyc_pathway_name"},
    {"col": "seed_subsystem", "name_col": "seed_subsystem_name"},
)

# ModelSEED IDs of the KEGG_CURRENCY_COMPOUNDS (cofactors / currency metabolites such as
# H2O, ATP, NAD(P)(H), CoA, CO2, phosphate). They take part in thousands of reactions, so
# they are never linked to reactions, pathways or subsystems.
MODELSEED_CURRENCY_COMPOUNDS = frozenset({
    "cpd00001",  # H2O
    "cpd00002",  # ATP
    "cpd00003",  # NAD
    "cpd00004",  # NADH
    "cpd00005",  # NADPH
    "cpd00006",  # NADP
    "cpd00007",  # O2
    "cpd00008",  # ADP
    "cpd00009",  # Phosphate
    "cpd00010",  # CoA
    "cpd00011",  # CO2
    "cpd00012",  # PPi
    "cpd00013",  # NH3
    "cpd19013",  # NH4+
    "cpd00014",  # UDP
    "cpd00015",  # FAD
    "cpd00018",  # AMP
    "cpd00025",  # H2O2
    "cpd11609",  # Acceptor
    "cpd11610",  # Reduced acceptor
    "cpd00031",  # GDP
    "cpd00038",  # GTP
    "cpd00067",  # H+
    "cpd11620",  # Reduced ferredoxin
    "cpd11621",  # Oxidized ferredoxin
    "cpd00982",  # FADH2
})


def _fetch_modelseed_table(kind: str, cache_path: Path) -> pd.DataFrame:
    """ModelSEED ``Biochemistry/<kind>_##.tsv`` parts (kind 'reaction' or 'compound'), concatenated
    and cached at ``cache_path`` on first use."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        log.info(f"Loading ModelSEED {kind}s from local cache: {cache_path}")
    else:
        parts = []
        part_idx = 0
        while True:  # the dev branch splits the table into <kind>_00.tsv, <kind>_01.tsv, ...
            resp = requests.get(f"{MODELSEED_RAW_URL}/Biochemistry/{kind}_{part_idx:02d}.tsv", timeout=30)
            if resp.status_code == 404:  # first missing index marks the end
                break
            resp.raise_for_status()
            parts.append(pd.read_csv(io.StringIO(resp.text), sep="\t", low_memory=False))
            part_idx += 1
        if not parts:
            raise RuntimeError(f"No ModelSEED {kind}_##.tsv files found on the dev branch.")
        log.info(f"Fetched and concatenated {len(parts)} ModelSEED {kind} part files")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(parts, ignore_index=True).to_csv(cache_path, sep="\t", index=False)
        log.info(f"Saved ModelSEED {kind}s cache to {cache_path}")
    return pd.read_csv(cache_path, sep="\t", low_memory=False)


def _live(df: pd.DataFrame) -> pd.DataFrame:
    """Rows that are not obsolete (``is_obsolete`` 0 or absent)."""
    if "is_obsolete" not in df.columns:
        return df
    return df[pd.to_numeric(df["is_obsolete"], errors="coerce").fillna(0).astype(int) == 0]


@lru_cache(maxsize=4)
def _get_modelseed_reactions(cache_path: Path) -> pd.DataFrame:
    """Live (non-obsolete) ModelSEED reactions, fetched and cached at ``cache_path`` if needed."""
    return _live(_fetch_modelseed_table("reaction", cache_path)).reset_index(drop=True)


@lru_cache(maxsize=4)
def _get_modelseed_compounds(cache_path: Path) -> pd.DataFrame:
    """Live (non-obsolete) ModelSEED compounds, fetched and cached at ``cache_path`` if needed."""
    return _live(_fetch_modelseed_table("compound", cache_path)).reset_index(drop=True)


@lru_cache(maxsize=8)
def _get_modelseed_reference(rel_path: str, cache_path: Path) -> pd.DataFrame:
    """One ModelSEEDDatabase TSV (``rel_path`` on the dev branch), cached at ``cache_path``."""
    cache_path = Path(cache_path)
    if not cache_path.exists():
        resp = requests.get(f"{MODELSEED_RAW_URL}/{rel_path}", timeout=60)
        resp.raise_for_status()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(resp.text)
        log.info(f"Saved ModelSEED {rel_path} to {cache_path}")
    return pd.read_csv(cache_path, sep="\t", dtype=str, keep_default_na=False)


def _split_top_level(text: str, sep: str) -> list[str]:
    """Split ``text`` on ``sep`` outside parentheses ('PWY-1 (a (b; c))' stays whole)."""
    parts, depth, current = [], 0, []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(depth - 1, 0)
        if ch == sep and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return parts


def _parse_pipe_field(value) -> dict[str, list[str]]:
    """Parse a ModelSEED 'aliases' or 'pathways' style field.

    Format: "MetaCyc: A (name a); B (name b)|KEGG: rn00330 (name); rn00791 (name)".
    Sources are separated by '|', the entries of one source by ';'. HTML entities in
    names ('&alpha;') are decoded first and splits ignore separators inside parentheses,
    so a name never breaks an entry; any ';' left inside an entry becomes ','
    because ';' is the multi-value separator of the annotation table.
    Returns {source: [entry, ...]}, e.g. {"KEGG": ["rn00330 (name)", ...]}.
    """
    from html import unescape

    result: dict[str, list[str]] = {}
    if not isinstance(value, str) or not value.strip():
        return result

    for block in _split_top_level(unescape(value), "|"):
        if ":" not in block:
            continue
        source, ids = block.split(":", 1)
        source = source.strip()
        id_list = [i.strip().replace(";", ",") for i in _split_top_level(ids, ";") if i.strip()]
        if source and id_list:
            result.setdefault(source, []).extend(id_list)
    return result


def _clean_term_name(name) -> str:
    """Display name safe for the ';'-separated annotation table (HTML tags removed)."""
    from html import unescape

    if not isinstance(name, str):
        return ""
    return re.sub(r"<[^>]+>", "", unescape(name)).replace(";", ",").strip()


def _build_ec_to_rxn(cache_path: Path) -> dict[str, set[str]]:
    """Complete EC number -> live ModelSEED reaction IDs."""
    df = _get_modelseed_reactions(cache_path)
    ec_map: dict[str, set[str]] = {}
    for rxn_id, ec_field in zip(df["id"], df["ec_numbers"]):
        if not isinstance(ec_field, str):
            continue
        for ec in ec_field.split("|"):
            ec = ec.replace("EC:", "").strip()
            if _EC_ID_RE.match(ec):
                ec_map.setdefault(ec, set()).add(rxn_id)
    return ec_map


def ec_cell_to_modelseed_rxns(cell, delimiter: str, ec_to_rxn: dict[str, set[str]]) -> Optional[str]:
    """';'-joined live ModelSEED reactions of one EC annotation cell (complete ECs only; the cell
    is split on ``delimiter`` and ';;'), or None."""
    rxns = sorted({r for ec in _parse_kegg_gene_ids(cell, delimiter, "ec") for r in ec_to_rxn.get(ec, ())})
    return ";".join(rxns) if rxns else None


def _build_cpd_to_rxn(cache_path: Path) -> dict[str, set[str]]:
    """Live ModelSEED compound -> the live reactions it takes part in (currency compounds excluded)."""
    df = _get_modelseed_reactions(cache_path)
    out: dict[str, set[str]] = {}
    for rxn_id, cpds in zip(df["id"], df["compound_ids"]):
        if not isinstance(cpds, str):
            continue
        for c in cpds.split(";"):
            c = c.strip()
            if c and c not in MODELSEED_CURRENCY_COMPOUNDS:
                out.setdefault(c, set()).add(rxn_id)
    return out


def _metacyc_pathway_names(cache_dir: Path) -> dict[str, str]:
    """MetaCyc pathway frame ID -> name. Class frames (the ``parent`` of another row, e.g.
    'Degradation', 'GLYCOLYSIS-VARIANTS') are not pathways and are left out."""
    tab = _get_modelseed_reference(MODELSEED_METACYC_PATHWAYS_PATH, Path(cache_dir) / "metacyc_pathways.tsv")
    classes = {p for v in tab["parent"] for p in str(v).split("|") if p}
    return {i: _clean_term_name(n) for i, n in zip(tab["id"], tab["name"]) if i and i not in classes}


def _build_rxn_to_metacyc(cache_path: Path, pathway_names: dict[str, str]) -> dict[str, set[str]]:
    """Live reaction -> MetaCyc pathway frames from its ``pathways`` field (classes and the KEGG
    maps, which duplicate kegg_pathway, are dropped)."""
    df = _get_modelseed_reactions(cache_path)
    out: dict[str, set[str]] = {}
    for rxn_id, field in zip(df["id"], df["pathways"]):
        ids = {e.split(" (", 1)[0].strip() for e in _parse_pipe_field(field).get("MetaCyc", [])}
        ids &= pathway_names.keys()
        if ids:
            out[rxn_id] = ids
    return out


def _seed_subsystems(cache_dir: Path) -> tuple[dict[str, set[str]], dict[str, str]]:
    """(reaction -> SEED subsystems, subsystem -> display name) from ModelSEED_Subsystems.tsv,
    without ``SEED_SUBSYSTEM_EXCLUDED_CLASSES``. Display name: 'Name (Class > Sub-class)'."""
    tab = _get_modelseed_reference(MODELSEED_SUBSYSTEMS_PATH, Path(cache_dir) / "seed_subsystems.tsv")
    tab = tab[~tab["Class"].str.strip().isin(SEED_SUBSYSTEM_EXCLUDED_CLASSES)]
    rxn_to_sub: dict[str, set[str]] = {}
    names: dict[str, str] = {}
    for cls, sub, name, rxn in zip(tab["Class"], tab["Sub-class"], tab["Name"], tab["Reaction"]):
        sid = name.strip().replace(";", ",")
        if not sid or not rxn.strip():
            continue
        rxn_to_sub.setdefault(rxn.strip(), set()).add(sid)
        path = " > ".join(p.strip() for p in (cls, sub) if p.strip() and p.strip() != "-")
        names.setdefault(sid, _clean_term_name(f"{sid.replace('_', ' ')} ({path})" if path else sid.replace("_", " ")))
    return rxn_to_sub, names


# -----------------------------------------------------------------------------
# Compound resolution: best library hit InChIKey -> ModelSEED cpd and KEGG compound IDs
# -----------------------------------------------------------------------------

_FULL_INCHIKEY_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
# Match tiers, strictest first: full key; first 25 characters (same skeleton and stereo layer,
# other protonation); first 14 characters (planar skeleton, any stereoisomer: MS/MS does not
# resolve stereochemistry, so every stereoisomer of the skeleton is a valid candidate).
COMPOUND_MATCH_TIERS = (("exact", 27), ("protonation", 25), ("planar", 14))


@dataclass
class CompoundIndex:
    """InChIKey prefixes (27/25/14 characters) -> live ModelSEED cpd IDs, for all compounds and
    for the compounds with a KEGG alias, plus cpd -> KEGG compound IDs."""
    cpd: Dict[int, Dict[str, set]]
    kegg_cpd: Dict[int, Dict[str, set]]
    cpd_to_kegg: Dict[str, set]


@lru_cache(maxsize=4)
def build_compound_index(cache_path: Path) -> CompoundIndex:
    df = _get_modelseed_compounds(Path(cache_path))
    df = df[["id", "inchikey", "aliases"]].dropna(subset=["inchikey"])
    cpd: Dict[int, Dict[str, set]] = {n: {} for _, n in COMPOUND_MATCH_TIERS}
    kegg_cpd: Dict[int, Dict[str, set]] = {n: {} for _, n in COMPOUND_MATCH_TIERS}
    cpd_to_kegg: Dict[str, set] = {}
    for cid, key, aliases in zip(df["id"], df["inchikey"].astype(str).str.strip().str.upper(), df["aliases"]):
        if not _FULL_INCHIKEY_RE.match(key):
            continue
        kegg = {k.strip() for k in _parse_pipe_field(aliases).get("KEGG", []) if re.fullmatch(r"C\d{5}", k.strip())}
        if kegg:
            cpd_to_kegg[cid] = kegg
        for _, n in COMPOUND_MATCH_TIERS:
            cpd[n].setdefault(key[:n], set()).add(cid)
            if kegg:
                kegg_cpd[n].setdefault(key[:n], set()).add(cid)
    return CompoundIndex(cpd, kegg_cpd, cpd_to_kegg)


def _tiered(lookup: Dict[int, Dict[str, set]], inchikey: str, planar: str) -> Tuple[set, Optional[str]]:
    for tier, n in COMPOUND_MATCH_TIERS:
        if n == 14:
            key = planar
        else:
            key = inchikey[:n] if _FULL_INCHIKEY_RE.match(inchikey) else ""
        hit = lookup[n].get(key) if key else None
        if hit:
            return set(hit), tier
    return set(), None


def resolve_compound(inchikey, planar_key, index: CompoundIndex) -> dict:
    """ModelSEED cpd and KEGG compound IDs of one structure, each from the strictest tier that
    matches (``COMPOUND_MATCH_TIERS``). ``inchikey`` is the full key (may be missing),
    ``planar_key`` its first block. Returns ``modelseed_id``, ``modelseed_match``,
    ``kegg_compound``, ``kegg_match`` (';'-joined IDs and tier names; None when unmatched)."""
    full = str(inchikey).strip().upper() if isinstance(inchikey, str) else ""
    planar = str(planar_key).strip().upper() if isinstance(planar_key, str) else ""
    if not re.fullmatch(r"[A-Z]{14}", planar):
        planar = full[:14] if _FULL_INCHIKEY_RE.match(full) else ""
    cpds, cpd_tier = _tiered(index.cpd, full, planar)
    kegg_cpds, kegg_tier = _tiered(index.kegg_cpd, full, planar)
    kegg = sorted({k for c in kegg_cpds for k in index.cpd_to_kegg.get(c, ())})
    return {"modelseed_id": ";".join(sorted(cpds)) or None, "modelseed_match": cpd_tier,
            "kegg_compound": ";".join(kegg) or None, "kegg_match": kegg_tier if kegg else None}


# =============================================================================
# Shared ModelSEED layer for integrated transcript + metabolite features
# =============================================================================

def _ids_in(cell, sep: str = ";") -> List[str]:
    if not isinstance(cell, str):
        return []
    return [t.strip() for t in cell.split(sep) if t.strip() and t.strip() != "Unassigned"]


def modelseed_term_lookups(cache_dir: Union[str, Path]) -> dict:
    """Everything ``add_modelseed_annotations`` and the genome-support filter need, built once:
    cpd -> reactions, reaction -> MetaCyc pathways / SEED subsystems, and the names of each level."""
    cache_dir = Path(cache_dir)
    rxn_path = cache_dir / "modelseed_reactions.tsv"
    reactions = _get_modelseed_reactions(rxn_path)
    pathway_names = _metacyc_pathway_names(cache_dir)
    rxn_to_sub, sub_names = _seed_subsystems(cache_dir)
    return {
        "cpd_to_rxn": _build_cpd_to_rxn(rxn_path),
        "metacyc_pathway": _build_rxn_to_metacyc(rxn_path, pathway_names),
        "seed_subsystem": rxn_to_sub,
        "names": {
            "modelseed_reaction": {i: _clean_term_name(n) for i, n in zip(reactions["id"], reactions["name"])},
            "metacyc_pathway": pathway_names,
            "seed_subsystem": sub_names,
        },
    }


def modelseed_terms(rxns: set, lookups: dict) -> Dict[str, set]:
    """{level column: term IDs} reached from a set of ModelSEED reactions."""
    return {
        "modelseed_reaction": set(rxns),
        "metacyc_pathway": {p for r in rxns for p in lookups["metacyc_pathway"].get(r, ())},
        "seed_subsystem": {s for r in rxns for s in lookups["seed_subsystem"].get(r, ())},
    }


def add_modelseed_annotations(
    df: pd.DataFrame,
    cache_dir: Union[str, Path],
    rxn_cols: Optional[List[str]] = None,
    cpd_cols: Optional[List[str]] = None,
    lookups: Optional[dict] = None,
    sep: str = ";",
) -> pd.DataFrame:
    """Add the three ModelSEED levels (``MODELSEED_LEVELS``) shared by every data type.

    Genes/proteins reach reactions through ``rxn_cols`` (``<ds>_modelseed_rxn``, from their EC
    numbers); metabolites through ``cpd_cols`` (``<ds>_modelseed_id``, the best library hit's
    compound) and every live reaction the compound takes part in (currency compounds excluded).
    Each reaction then gives its MetaCyc pathways and SEED subsystems. ID and name columns are
    aligned by position; rows with nothing linked are None.
    """
    df = df.copy()
    rxn_cols = [c for c in (rxn_cols or []) if c in df.columns]
    cpd_cols = [c for c in (cpd_cols or []) if c in df.columns]
    if not (rxn_cols or cpd_cols):
        log.warning("ModelSEED annotation: no modelseed_rxn or modelseed_id columns; skipping.")
        return df
    lookups = lookups or modelseed_term_lookups(cache_dir)

    def _rxns(row) -> set:
        out = {r for c in rxn_cols for r in _ids_in(row[c], sep)}
        out |= {r for c in cpd_cols for cpd in _ids_in(row[c], sep) for r in lookups["cpd_to_rxn"].get(cpd, ())}
        return out

    terms = [modelseed_terms(_rxns(row), lookups) for _, row in df[rxn_cols + cpd_cols].iterrows()]
    prefixes = df.index.to_series().astype(str).str.split("_", n=1).str[0]
    for level in MODELSEED_LEVELS:
        col, name_col = level["col"], level["name_col"]
        names = lookups["names"][col]
        ids = [sorted(t[col]) for t in terms]
        df[col] = [sep.join(i) if i else None for i in ids]
        df[name_col] = [sep.join(names.get(x, "") for x in i) if i else None for i in ids]
        counts = df[col].notna().groupby(prefixes).sum().to_dict()
        n_terms = len({x for i in ids for x in i})
        log.info(f"ModelSEED annotation: {col}: {n_terms} distinct terms; features annotated by dataset: {counts}")
    return df


def modelseed_genome_support(genome_df: pd.DataFrame, rxn_cols: List[str], lookups: dict) -> Dict[str, set]:
    """{level column: term IDs} reached by at least one gene/protein of the full tx/px annotation
    tables (``rxn_cols``: their ``<ds>_modelseed_rxn`` columns)."""
    rxns = {r for c in rxn_cols if c in genome_df.columns for cell in genome_df[c] for r in _ids_in(cell)}
    return modelseed_terms(rxns, lookups)


# =============================================================================
# Validation helpers
# =============================================================================

def _validate_annotation_metabolite_ids(annotation_df: pd.DataFrame, raw_data: pd.DataFrame) -> None:
    """
    Validate that metabolite IDs in annotation table match those in raw data.

    Args:
        annotation_df (pd.DataFrame): Annotation table with metabolome_id as index
        raw_data (pd.DataFrame): Raw metabolomics data with CompoundID column or metabolite IDs as index
    """

    # Get metabolite IDs from raw data
    if not raw_data.empty:
        if 'CompoundID' in raw_data.columns:
            raw_data_metabolites = set(raw_data['CompoundID'].tolist())
        else:
            raw_data_metabolites = set(raw_data.index.tolist())
    else:
        raw_data_metabolites = set()

    # Get metabolite IDs from annotation table (should be in index as metabolome_id)
    if hasattr(annotation_df.index, 'name') and annotation_df.index.name == 'metabolome_id':
        annotation_metabolites = set(annotation_df.index.tolist())
    elif 'metabolome_id' in annotation_df.columns:
        annotation_metabolites = set(annotation_df['metabolome_id'].tolist())
    else:
        # Fallback to index if no metabolome_id column
        annotation_metabolites = set(annotation_df.index.tolist())

    # Calculate overlap statistics
    common_metabolites = raw_data_metabolites.intersection(annotation_metabolites)
    raw_only = raw_data_metabolites - annotation_metabolites
    annotation_only = annotation_metabolites - raw_data_metabolites

    overlap_pct = (
        len(common_metabolites) / len(raw_data_metabolites) * 100
        if len(raw_data_metabolites) > 0 else 0
    )

    log.info(f"Metabolite ID Validation Results:")
    log.info(f"  Raw data metabolites: {len(raw_data_metabolites)}")
    log.info(f"  Annotation metabolites: {len(annotation_metabolites)}")
    log.info(f"  Common metabolites: {len(common_metabolites)} ({overlap_pct:.1f}% of raw data)")

    if overlap_pct < 50:
        log.warning(f"Low metabolite ID overlap ({overlap_pct:.1f}%) between raw data and annotations")
    if overlap_pct == 0:
        log.info("Raw data metabolite IDs (first 10):")
        log.info(list(raw_data_metabolites)[:10])
        log.info("Annotation metabolite IDs (first 10):")
        log.info(list(annotation_metabolites)[:10])
        raise ValueError("No matching metabolite IDs found between raw data and annotations, something is wrong.")


# =============================================================================
# Annotation table generators
# =============================================================================

# GNPS library-hit quality filter (datasets.mx.library_filter in data_processing.yml).
# MQScore is the modified-cosine spectral similarity, SharedPeaks the number of matched
# fragment peaks; 0.7 / 6 are the GNPS molecular-networking library-search defaults.
# enabled: false keeps every hit; a None threshold is not applied.
MX_LIBRARY_FILTER_DEFAULTS = {"enabled": True, "min_cosine": 0.7, "min_shared_peaks": 6}
_PLANAR_INCHIKEY_RE = r"[A-Z]{14}"
# Output column -> library-results column pooled per feature (InChiKey uses inchikey_col)
_MX_POOLED_COLUMNS = (
    "molecular_formula", "Compound_Name", "Smiles", "INCHI", "InChiKey", "superclass", "class",
    "subclass", "npclassifier_superclass", "npclassifier_class", "npclassifier_pathway", "library_usi",
)


def library_filter_settings(library_filter: Optional[dict]) -> dict:
    """``datasets.mx.library_filter`` merged with ``MX_LIBRARY_FILTER_DEFAULTS`` and checked."""
    settings = {**MX_LIBRARY_FILTER_DEFAULTS, **(library_filter or {})}
    unknown = sorted(set(settings) - set(MX_LIBRARY_FILTER_DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown key(s) {unknown} in datasets.mx.library_filter; "
                         f"allowed: {sorted(MX_LIBRARY_FILTER_DEFAULTS)}.")
    if not isinstance(settings["enabled"], bool):
        raise ValueError("datasets.mx.library_filter.enabled must be true or false, "
                         f"not {settings['enabled']!r}.")
    for key in ("min_cosine", "min_shared_peaks"):
        value = settings[key]
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise ValueError(f"datasets.mx.library_filter.{key} must be a number or null, not {value!r}.")
    return settings


def describe_library_filter(settings: dict) -> str:
    """Human-readable summary of the library filter settings, for logs."""
    if not settings["enabled"]:
        return "disabled: every library hit is used"
    checks = [f"{col} >= {settings[key]}" for col, key in (("MQScore", "min_cosine"), ("SharedPeaks", "min_shared_peaks"))
              if settings[key] is not None]
    return ", ".join(checks) if checks else "no thresholds set: every library hit is used"


def filter_library_hits(
    hits: pd.DataFrame,
    min_cosine: Optional[float] = MX_LIBRARY_FILTER_DEFAULTS["min_cosine"],
    min_shared_peaks: Optional[int] = MX_LIBRARY_FILTER_DEFAULTS["min_shared_peaks"],
) -> pd.DataFrame:
    """Keep GNPS library hits with ``MQScore >= min_cosine`` and ``SharedPeaks >= min_shared_peaks``.
    A threshold of None is not applied."""
    thresholds = {col: t for col, t in (("MQScore", min_cosine), ("SharedPeaks", min_shared_peaks)) if t is not None}
    missing = [c for c in thresholds if c not in hits.columns]
    if missing:
        raise ValueError(
            f"Library-results file is missing column(s) {missing} needed for "
            "datasets.mx.library_filter (GNPS/GNPS2 library-results files contain both)."
        )
    keep = pd.Series(True, index=hits.index)
    for col, threshold in thresholds.items():
        keep &= pd.to_numeric(hits[col], errors="coerce") >= threshold
    return hits[keep]


def _library_hit_compound_keys(hits: pd.DataFrame, inchikey_col: str) -> pd.Series:
    """Planar InChIKey (first 14-character block) of every hit; '' when the hit has no structure.

    Uses ``InChIKey-Planar`` when the column is present and valid for the hit, else the
    first 14 characters of the hit's InChIKey.
    """
    full = hits[inchikey_col].astype("string").str.strip().str.upper().str[:14]
    if "InChIKey-Planar" in hits.columns:
        planar = hits["InChIKey-Planar"].astype("string").str.strip().str.upper()
        key = planar.where(planar.str.fullmatch(_PLANAR_INCHIKEY_RE).fillna(False), full)
    else:
        key = full
    return key.where(key.str.fullmatch(_PLANAR_INCHIKEY_RE).fillna(False), "").astype(str)


# How a feature's library identification is placed in KEGG and ModelSEED
# (datasets.mx.compound_matching in data_processing.yml). When the best structure-bearing hit's
# structure is in neither database, the highest-ranked hit whose MQScore is within
# fallback_margin of it and whose structure is in one of them is used instead (0: best hit only).
MX_COMPOUND_MATCHING_DEFAULTS = {"fallback_margin": 0.1}
# Per-feature columns written by choose_compound_hits
COMPOUND_HIT_COLUMNS = ("compound_key", "compound_hit", "compound_hit_rank", "library_score",
                        "modelseed_id", "modelseed_match", "kegg_compound", "kegg_match")


def compound_matching_settings(compound_matching: Optional[dict]) -> dict:
    """``datasets.mx.compound_matching`` merged with ``MX_COMPOUND_MATCHING_DEFAULTS`` and checked
    (a null margin means 0: best hit only)."""
    settings = {**MX_COMPOUND_MATCHING_DEFAULTS, **(compound_matching or {})}
    unknown = sorted(set(settings) - set(MX_COMPOUND_MATCHING_DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown key(s) {unknown} in datasets.mx.compound_matching; "
                         f"allowed: {sorted(MX_COMPOUND_MATCHING_DEFAULTS)}.")
    margin = settings["fallback_margin"]
    if margin is None:
        margin = 0.0
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not 0 <= margin < 1:
        raise ValueError("datasets.mx.compound_matching.fallback_margin must be a number in [0, 1) or null, "
                         f"not {settings['fallback_margin']!r}.")
    settings["fallback_margin"] = float(margin)
    return settings


def choose_compound_hits(
    hits: pd.DataFrame,
    inchikey_col: str,
    index: CompoundIndex,
    fallback_margin: float = MX_COMPOUND_MATCHING_DEFAULTS["fallback_margin"],
    id_col: str = "metabolite_id",
) -> pd.DataFrame:
    """
    Per feature, the one library hit that identifies its compound, and that compound's
    ModelSEED and KEGG IDs (``resolve_compound``).

    Structure-bearing hits are ranked by MQScore (ties: more shared peaks). The best one is
    used unless its structure is in neither database; then the highest-ranked hit within
    ``fallback_margin`` MQScore of it whose structure is in one of them is used (a near-tie,
    e.g. a tautomer or another name of the same compound that the library drew differently).
    The chosen hit defines all of: ``compound_key`` (its planar InChIKey), ``compound_hit``
    (its name), ``compound_hit_rank`` (1 = the best hit's compound; ranks count distinct planar
    keys, since libraries list one compound several times), ``modelseed_id`` / ``modelseed_match``
    and ``kegg_compound`` / ``kegg_match``. ``library_score`` is the feature's highest MQScore.

    Features measured more than once (adducts, in-source fragments, several chromatographies)
    share a ``compound_key``, so each compound can be counted once.
    """
    cols = list(COMPOUND_HIT_COLUMNS)
    if hits.empty:
        return pd.DataFrame(columns=cols)
    h = hits.assign(
        _score=pd.to_numeric(hits["MQScore"], errors="coerce"),
        _shared=pd.to_numeric(hits["SharedPeaks"], errors="coerce") if "SharedPeaks" in hits.columns else np.nan,
        _key=_library_hit_compound_keys(hits, inchikey_col),
        _full=hits[inchikey_col].astype("string").str.strip().str.upper().fillna(""),
        _name=hits["Compound_Name"].astype("string").fillna("") if "Compound_Name" in hits.columns else "",
    )
    out = pd.DataFrame({"library_score": h.groupby(id_col)["_score"].max()}, columns=cols)
    keyed = h[h["_key"] != ""].sort_values([id_col, "_score", "_shared"], ascending=[True, False, False])
    chosen = {}
    for fid, g in keyed.groupby(id_col, sort=False):
        top = g["_score"].iloc[0]
        pick, seen = None, []
        for key, full, name, score in zip(g["_key"], g["_full"], g["_name"], g["_score"]):
            if seen and not score >= top - fallback_margin - 1e-9:   # ranked: nothing further is in range
                break
            if key not in seen:          # rank = distinct candidate compounds (libraries repeat entries)
                seen.append(key)
            rank = seen.index(key) + 1
            res = resolve_compound(full if _FULL_INCHIKEY_RE.match(full) else "", key, index)
            if pick is None:
                pick = (rank, key, name, res)
            if res["modelseed_id"] or res["kegg_compound"]:
                pick = (rank, key, name, res)
                break
        rank, key, name, res = pick
        chosen[fid] = {"compound_key": key, "compound_hit": name or None, "compound_hit_rank": rank, **res}
    if chosen:
        picked = pd.DataFrame.from_dict(chosen, orient="index")
        for col in cols:
            if col != "library_score":
                out[col] = picked[col].reindex(out.index)
    out["compound_key"] = out["compound_key"].fillna("").astype(str)
    out["compound_hit_rank"] = pd.to_numeric(out["compound_hit_rank"], errors="coerce")
    text = [c for c in cols if c not in ("compound_key", "compound_hit_rank", "library_score")]
    out[text] = out[text].astype(object).where(out[text].notna(), None)
    return out[cols]


def _concat_unique_values(series: pd.Series) -> Optional[str]:
    """Concatenate unique non-missing values with ';;'."""
    unique_vals = sorted({
        str(val).strip() for val in series.dropna()
        if str(val).strip().lower() not in ("nan", "none", "", "n/a")
    })
    return ";;".join(unique_vals) if unique_vals else None


# Everything Bagel feature library search column -> GNPS2 FBMN library-results column, so both
# methods' hits are filtered, matched and pooled by the same code. Compound_Name is
# PREFERRED_NAME, else NAME (which carries the adduct, e.g. "PI 34:2 [M-H]-").
_EVERYTHING_BAGEL_LIBRARY_COLUMNS = {
    "query_scan": "#Scan#",
    "cosine": "MQScore",
    "matched_peaks": "SharedPeaks",
    "INCHIAUX": "InChIKey",
    "INCHI": "INCHI",
    "SMILES": "Smiles",
    "FORMULA": "molecular_formula",
    "CHEMONT_SUPERCLASS": "superclass",
    "CHEMONT_CLASS": "class",
    "CHEMONT_SUBCLASS": "subclass",
    "NPCLASSIFIER_SUPERCLASS": "npclassifier_superclass",
    "NPCLASSIFIER_CLASS": "npclassifier_class",
    "NPCLASSIFIER_PATHWAY": "npclassifier_pathway",
    "USI": "library_usi",
}
_EVERYTHING_BAGEL_REQUIRED_LIBRARY_COLUMNS = ("query_scan", "cosine", "matched_peaks", "INCHIAUX", "NAME")


def _read_everything_bagel_library(path: str) -> pd.DataFrame:
    """Everything Bagel ``merged_feature_library_search_results.tsv`` in GNPS2 FBMN library-results columns."""
    hits = pd.read_csv(path, sep="\t", low_memory=False)
    missing = [c for c in _EVERYTHING_BAGEL_REQUIRED_LIBRARY_COLUMNS if c not in hits.columns]
    if missing:
        raise ValueError(f"Everything Bagel library results {path} are missing column(s) {missing}.")
    hits = hits.replace({"N/A": np.nan, "": np.nan})
    out = pd.DataFrame(
        {dst: hits[src] if src in hits.columns else np.nan for src, dst in _EVERYTHING_BAGEL_LIBRARY_COLUMNS.items()},
        index=hits.index,
    )
    preferred = hits["PREFERRED_NAME"] if "PREFERRED_NAME" in hits.columns else pd.Series(np.nan, index=hits.index)
    preferred = preferred.astype("string").str.strip().replace("", pd.NA)
    out["Compound_Name"] = preferred.fillna(hits["NAME"].astype("string")).astype(object)
    scans = pd.to_numeric(out["#Scan#"], errors="coerce")
    if scans.isna().any():
        raise ValueError(f"Everything Bagel library results {path} have non-numeric query_scan values.")
    out["#Scan#"] = scans.astype("int64")
    return out


def _mx_library_files(dataset_raw_dir: str, chrom: str, polarities: list[str], method: str) -> list[tuple[str, str]]:
    """``(path, polarity code)`` of the library-search results of one chromatography."""
    if method == "everything_bagel":
        found = []
        for polarity_code in polarities:
            pol_dir = _mx_polarity_dir(dataset_raw_dir, chrom, polarity_code)
            path = _everything_bagel_file(pol_dir, EVERYTHING_BAGEL_LIBRARY_FILE)
            if path is not None:
                found.append((str(path), polarity_code))
            elif pol_dir is not None:
                log.warning(f"No {EVERYTHING_BAGEL_LIBRARY_FILE} in {pol_dir}; its features stay unannotated.")
        return found
    found = []
    pattern = os.path.expanduser(f"{dataset_raw_dir}/{chrom}/**/*library-results.tsv")
    for file_path in sorted(glob.glob(pattern, recursive=True)):
        file_path_lower = file_path.lower()
        file_polarity = next((code for code, name in _FILE_POLARITY.items() if name in file_path_lower), None)
        if file_polarity is None:
            log.warning("Skipping library-results file without recognized polarity: %s", file_path)
            continue
        if file_polarity in polarities:
            found.append((file_path, file_polarity))
    return found


def read_mx_library_hits(dataset_raw_dir: str, chromatography, polarity,
                         method: str = prep.DEFAULT_MX_METHOD) -> pd.DataFrame:
    """
    Every library hit of the configured chromatographies/polarities, in GNPS2 FBMN
    library-results columns (``#Scan#``, ``MQScore``, ``SharedPeaks``, ``InChIKey``,
    ``Compound_Name``, ...), with ``metabolite_id`` = the hit feature's ``CompoundID``
    (``mx_<scan>``, suffixed ``_<chromatography>_<polarity>`` when several combinations are
    configured). Empty when no library-search file is found.
    """
    prep._check_choice(method, prep.MX_METHODS, "datasets.mx.method")
    chromatographies = normalize_mx_config_values(chromatography, "chromatography")
    polarities = normalize_mx_polarities(polarity)
    multigroup = len(chromatographies) > 1 or len(polarities) > 1
    frames = []
    for chrom in chromatographies:
        for file_path, polarity_code in _mx_library_files(dataset_raw_dir, chrom, polarities, method):
            if method == "everything_bagel":
                df = _read_everything_bagel_library(file_path)
            else:
                df = pd.read_csv(file_path, sep="\t")
            df["metabolite_id"] = _mx_feature_ids(df["#Scan#"], chrom, polarity_code, multigroup)
            frames.append(df)
    if not frames:
        log.warning(f"No library-search results found under {dataset_raw_dir}; MX features stay unannotated.")
        return pd.DataFrame()
    return pd.concat(frames, axis=0, ignore_index=True)


def _mx_optional_file(dataset_raw_dir: str, chrom: str, polarity_code: str, method: str,
                      bagel_name: str, standard_suffix: Optional[str]) -> tuple[Optional[str], str]:
    """One optional result file of a chromatography/polarity, and the pattern searched (for messages).

    everything_bagel: ``<CHROM>/<POS|NEG>/[<task id>-]<bagel_name>``. standard: the single
    ``<CHROM>/**/*_<positive|negative>_<standard_suffix>`` (None: the method has no such file).
    Several standard matches are an error.
    """
    if method == "everything_bagel":
        pattern = str(Path(dataset_raw_dir) / chrom / polarity_code / f"[<task id>-]{bagel_name}")
        path = _everything_bagel_file(_mx_polarity_dir(dataset_raw_dir, chrom, polarity_code), bagel_name)
        return (str(path) if path is not None else None), pattern
    if standard_suffix is None:
        return None, ""
    pattern = str(Path(dataset_raw_dir) / chrom / "**" / f"*_{_FILE_POLARITY[polarity_code]}_{standard_suffix}")
    found = sorted(glob.glob(os.path.expanduser(pattern), recursive=True))
    if len(found) > 1:
        raise ValueError(f"Several files match {pattern}: {found}. Keep one per chromatography and polarity.")
    return (found[0] if found else None), pattern


def _numeric_row_ids(values: pd.Series, column: str, path: str) -> pd.Series:
    ids = pd.to_numeric(values, errors="coerce")
    if ids.isna().any() or (ids % 1 != 0).any():
        raise ValueError(f"{path}: column '{column}' must hold the integer feature row IDs.")
    return ids.astype("int64")


def read_mx_network(dataset_raw_dir: str, chromatography, polarity, method: str,
                    feature_ids) -> pd.DataFrame:
    """
    The GNPS2 molecular network (``filtered_pairs.tsv``: ``CLUSTERID1``, ``CLUSTERID2``,
    ``Cosine``; the cluster IDs are feature row IDs) between features of the data.

    Everything Bagel: ``<CHROM>/<POS|NEG>/[<task id>-]filtered_pairs.tsv``; standard (optional, the FBMN
    task's file renamed): ``<CHROM>/**/*_<positive|negative>_filtered_pairs.tsv``. Feature IDs
    are built as for the peak tables. Edges are kept when both ends are in ``feature_ids``
    (isotopes and blank-filtered features drop out) and are undirected (``source < target``,
    one row per pair). GNPS's ``ComponentIndex`` is not used: molecular families are
    recomputed on the analysed features.

    Returns:
        ``MX_NETWORK_COLUMNS`` with an ``edge`` index; empty when no file is found.
    """
    prep._check_choice(method, prep.MX_METHODS, "datasets.mx.method")
    chromatographies = normalize_mx_config_values(chromatography, "chromatography")
    polarities = normalize_mx_polarities(polarity)
    multigroup = len(chromatographies) > 1 or len(polarities) > 1
    keep = set(feature_ids)
    frames = []
    for chrom in chromatographies:
        for polarity_code in polarities:
            path, pattern = _mx_optional_file(dataset_raw_dir, chrom, polarity_code, method,
                                              EVERYTHING_BAGEL_NETWORK_FILE, STANDARD_NETWORK_SUFFIX)
            if path is None:
                log.info(f"No molecular-network file ({pattern}); {chrom} {polarity_code} features get no "
                         "molecular-network context.")
                continue
            pairs = pd.read_csv(path, sep="\t")
            missing = [c for c in ("CLUSTERID1", "CLUSTERID2", "Cosine") if c not in pairs.columns]
            if missing:
                raise ValueError(f"Molecular-network file {path} is missing column(s) {missing}.")
            a = _mx_feature_ids(_numeric_row_ids(pairs["CLUSTERID1"], "CLUSTERID1", path), chrom, polarity_code,
                                multigroup)
            b = _mx_feature_ids(_numeric_row_ids(pairs["CLUSTERID2"], "CLUSTERID2", path), chrom, polarity_code,
                                multigroup)
            edges = pd.DataFrame({"source": a.where(a < b, b), "target": b.where(a < b, a),
                                  "cosine": pd.to_numeric(pairs["Cosine"], errors="coerce")})
            inside = edges["source"].isin(keep) & edges["target"].isin(keep) & (edges["source"] != edges["target"])
            log.info(f"Molecular network {path}: {len(edges)} edges, {int(inside.sum())} between features "
                     "of the data.")
            frames.append(edges[inside])
    if not frames:
        return pd.DataFrame(columns=list(MX_NETWORK_COLUMNS), index=pd.RangeIndex(0, name="edge"))
    out = (pd.concat(frames, ignore_index=True)
           .sort_values("cosine", ascending=False)
           .drop_duplicates(["source", "target"])
           .sort_values(["source", "target"])
           .reset_index(drop=True))
    out.index.name = "edge"
    return out


def read_mx_formulas(dataset_raw_dir: str, chromatography, polarity, method: str) -> pd.DataFrame:
    """
    Everything Bagel predicted molecular formulas (``formula_consensus.tsv``), indexed by
    feature ID, with ``MX_FORMULA_COLUMNS``: ``predicted_formula`` = ``consensus_formula``
    (accepted BUDDY formulas at estimated FDR <= 0.05, one-hop network consensus, or the
    library hit's formula) and ``formula_source`` (which of these). Features without a
    consensus formula (low-confidence or no candidate) are left out. Empty for the standard
    method or when no file is found.
    """
    prep._check_choice(method, prep.MX_METHODS, "datasets.mx.method")
    empty = pd.DataFrame(columns=list(MX_FORMULA_COLUMNS), dtype=object)
    if method != "everything_bagel":
        return empty
    chromatographies = normalize_mx_config_values(chromatography, "chromatography")
    polarities = normalize_mx_polarities(polarity)
    multigroup = len(chromatographies) > 1 or len(polarities) > 1
    frames = []
    for chrom in chromatographies:
        for polarity_code in polarities:
            path, pattern = _mx_optional_file(dataset_raw_dir, chrom, polarity_code, method,
                                              EVERYTHING_BAGEL_FORMULA_FILE, None)
            if path is None:
                log.info(f"No formula file ({pattern}); {chrom} {polarity_code} features get no predicted formula.")
                continue
            table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
            missing = [c for c in ("feature_id", "consensus_formula", "formula_source") if c not in table.columns]
            if missing:
                raise ValueError(f"Formula file {path} is missing column(s) {missing}.")
            formula = table["consensus_formula"].str.strip()
            table = table[formula.ne("") & formula.str.upper().ne("N/A")]
            ids = _mx_feature_ids(_numeric_row_ids(table["feature_id"], "feature_id", path), chrom, polarity_code,
                                  multigroup)
            source = table["formula_source"].str.strip()
            frame = pd.DataFrame({"predicted_formula": table["consensus_formula"].str.strip().to_numpy(),
                                  "formula_source": source.where(source != "", None).to_numpy()},
                                 index=pd.Index(ids.to_numpy()))
            log.info(f"Predicted formulas {path}: {len(frame)} features with a consensus formula "
                     f"({frame['formula_source'].value_counts().to_dict()}).")
            frames.append(frame)
    if not frames:
        return empty
    out = pd.concat(frames)
    return out[~out.index.duplicated()]


def generate_mx_annotation_table(
    raw_data: pd.DataFrame,
    dataset_raw_dir: str,
    polarity,
    output_dir: str,
    output_filename: str,
    inchikey_col: str = None,
    overwrite: bool = False,
    chromatography=None,
    library_filter: Optional[dict] = None,
    compound_matching: Optional[dict] = None,
    method: str = prep.DEFAULT_MX_METHOD,
    blank_filter: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Generate metabolite ID to annotation mapping table for metabolomics data.

    Library hits are read by ``read_mx_library_hits`` (``method``'s files, in the GNPS2 FBMN
    library-results columns).

    With ``library_filter.enabled`` (default), GNPS library hits are kept only when
    ``MQScore >= min_cosine`` and ``SharedPeaks >= min_shared_peaks`` (a null threshold is
    not applied; defaults ``MX_LIBRARY_FILTER_DEFAULTS``); disabled, every hit is used. The
    kept hits of a feature are pooled (unique values joined with ';;').

    Besides the pooled library columns, every feature gets ``mz`` and ``rt`` (from the
    peak table) and the ``COMPOUND_HIT_COLUMNS`` of ``choose_compound_hits``: one identifying
    hit (the best structure-bearing hit, or a near-tie within ``compound_matching.fallback_margin``
    when the best one's structure is in neither database) defines ``compound_key`` ('' when
    unannotated), ``compound_hit``, ``compound_hit_rank`` and the ModelSEED (``modelseed_id``)
    and KEGG (``kegg_compound``) compounds, resolved by ``resolve_compound`` (exact key, then 25
    characters, then the planar skeleton; tier in ``modelseed_match`` / ``kegg_match``).
    ``library_score`` is the best MQScore. The other hits are display only.

    Args:
        raw_data: Raw metabolomics data DataFrame
        dataset_raw_dir: Directory containing raw dataset files
        polarity: Configured polarity or polarities (POS/NEG).
        output_dir: Output directory for saving annotation map
        output_filename: Filename for saving the annotation map
        inchikey_col: Exact column header in the library-results file containing InChIKey values.
            Required — raises ValueError if not provided.
        overwrite: Overwrite existing output if True
        chromatography: Configured chromatography folder(s).
        library_filter: ``{enabled, min_cosine, min_shared_peaks}`` (datasets.mx.library_filter).
        compound_matching: ``{fallback_margin}`` (datasets.mx.compound_matching).
        method: ``datasets.mx.method`` (``prep.MX_METHODS``).
        blank_filter: ``datasets.mx.blank_filter`` (everything_bagel only; for the features' m/z and RT).

    Returns:
        pd.DataFrame: annotation_table DataFrame indexed by ``metabolome_id``
    """
    if not inchikey_col:
        raise ValueError(
            "inchikey_col must be specified in datasets.mx.annotation_columns.inchikey_col "
            "in data_processing.yml."
        )
    lib_filter = library_filter_settings(library_filter)
    matching = compound_matching_settings(compound_matching)

    # Get metabolite IDs from raw data
    if not raw_data.empty:
        if 'CompoundID' in raw_data.columns:
            metabolite_ids = set(raw_data['CompoundID'].tolist())
        else:
            metabolite_ids = set(raw_data.index.tolist())
    else:
        metabolite_ids = set()

    log.info(f"Found {len(metabolite_ids)} metabolites in raw data")

    chromatographies = normalize_mx_config_values(chromatography, "chromatography")
    polarities = normalize_mx_polarities(polarity)
    log.info(f"Looking for {method} library-search results in {dataset_raw_dir}")
    fbmn_data = read_mx_library_hits(dataset_raw_dir, chromatographies, polarities, method)

    best = pd.DataFrame(columns=list(COMPOUND_HIT_COLUMNS))
    if not fbmn_data.empty:
        if inchikey_col not in fbmn_data.columns:
            raise ValueError(
                f"InChIKey column '{inchikey_col}' not found in library-results file. "
                f"Available columns: {list(fbmn_data.columns)}. "
                "Update datasets.mx.annotation_columns.inchikey_col in data_processing.yml."
            )
        n_hits, n_feats = len(fbmn_data), fbmn_data["metabolite_id"].nunique()
        if lib_filter["enabled"]:
            fbmn_data = filter_library_hits(fbmn_data, lib_filter["min_cosine"], lib_filter["min_shared_peaks"])
        log.info(
            f"Library filter ({describe_library_filter(lib_filter)}): kept {len(fbmn_data)}/{n_hits} hits, "
            f"{fbmn_data['metabolite_id'].nunique()}/{n_feats} features with a hit."
        )
        # One identifying hit per feature, placed in ModelSEED and KEGG (tiered InChIKey match)
        index = build_compound_index(Path(output_dir) / "modelseed_compounds.tsv")
        best = choose_compound_hits(fbmn_data[fbmn_data["metabolite_id"].isin(metabolite_ids)], inchikey_col,
                                    index, matching["fallback_margin"])

    # Pool the kept hits per metabolite
    log.info("Creating metabolite annotation mapping...")
    mapping_df = pd.DataFrame(
        index=pd.Index(sorted(metabolite_ids), name="metabolome_id"),
        columns=list(_MX_POOLED_COLUMNS),
        dtype=object,
    )
    if not fbmn_data.empty:
        grouped = fbmn_data[fbmn_data["metabolite_id"].isin(metabolite_ids)].groupby("metabolite_id")
        for out_col in _MX_POOLED_COLUMNS:
            src_col = inchikey_col if out_col == "InChiKey" else out_col
            if src_col in fbmn_data.columns:
                mapping_df[out_col] = grouped[src_col].agg(_concat_unique_values).reindex(mapping_df.index)
    mapping_df = mapping_df.astype(object).where(mapping_df.notna(), None)  # None = no annotation
    mapping_df = mapping_df.map(lambda x: str(x).replace('|', ';;') if isinstance(x, str) else x)
    mapping_df['display_name'] = mapping_df['Compound_Name']

    # Measured m/z and retention time, then the identifying library hit and its database IDs
    feature_info = get_mx_feature_info(dataset_raw_dir, chromatographies, polarities, method, blank_filter)
    mapping_df["mz"] = feature_info["mz"].reindex(mapping_df.index)
    mapping_df["rt"] = feature_info["rt"].reindex(mapping_df.index)
    n_no_mz = int(mapping_df["mz"].isna().sum())
    if n_no_mz:
        log.warning(f"{n_no_mz}/{len(mapping_df)} metabolites have no m/z / retention time in the peak tables.")
    # Predicted molecular formulas (everything_bagel; display only, never an annotation term)
    formulas = read_mx_formulas(dataset_raw_dir, chromatographies, polarities, method)
    if not formulas.empty:
        for col in MX_FORMULA_COLUMNS:
            values = formulas[col].reindex(mapping_df.index)
            mapping_df[col] = values.astype(object).where(values.notna(), None)
        log.info(f"{int(mapping_df['predicted_formula'].notna().sum())}/{len(mapping_df)} metabolites have a "
                 "predicted formula.")
    best = best.reindex(mapping_df.index)
    for col in COMPOUND_HIT_COLUMNS:
        if col == "compound_key":
            mapping_df[col] = best[col].fillna("").astype(str)
        elif col in ("compound_hit_rank", "library_score"):
            mapping_df[col] = pd.to_numeric(best[col], errors="coerce")
        else:
            mapping_df[col] = best[col].astype(object).where(best[col].notna(), None)
    keyed = mapping_df.index[mapping_df["compound_key"] != ""]
    n_fallback = int((mapping_df.loc[keyed, "compound_hit_rank"] > 1).sum())
    log.info(f"Compound matching (fallback_margin {matching['fallback_margin']}): {n_fallback} of the "
             f"{len(keyed)} features with a structure use a lower-ranked hit, because their best hit's "
             "structure is in neither ModelSEED nor KEGG.")
    for col, label in (("modelseed_match", "ModelSEED compound"), ("kegg_match", "KEGG compound")):
        tiers = mapping_df.loc[keyed, col].value_counts().to_dict()
        log.info(f"{label} matches of the {len(keyed)} features with a structure: "
                 f"{sum(tiers.values())} ({tiers}); unmatched {len(keyed) - sum(tiers.values())}")

    if not raw_data.empty and not mapping_df.empty:
        _validate_annotation_metabolite_ids(mapping_df, raw_data)
    else:
        if raw_data.empty:
            log.warning("Raw data is empty, skipping validation")
        if mapping_df.empty:
            log.warning("Annotation table is empty, skipping validation")

    os.makedirs(output_dir, exist_ok=True)
    write_integration_file(data=mapping_df, output_dir=output_dir, filename=output_filename, indexing=True)

    total_rows = len(mapping_df)
    annotated_count = mapping_df.dropna(subset=['INCHI', 'InChiKey'], how='all').shape[0]

    multi_annotation_count = 0
    for col in ['Compound_Name', 'superclass', 'class', 'subclass']:
        if col in mapping_df.columns:
            multi_count = mapping_df[col].astype("string").str.contains(';;', na=False).sum()
            if multi_count > 0:
                multi_annotation_count = max(multi_annotation_count, multi_count)

    keys = mapping_df["compound_key"][mapping_df["compound_key"] != ""]
    log.info(f"Created annotation mapping with {total_rows} rows")
    log.info(f"Metabolites with annotations: {annotated_count}")
    log.info(f"Metabolites without annotations: {total_rows - annotated_count}")
    log.info(f"Metabolites with multiple annotations: {multi_annotation_count}")
    log.info(
        f"Metabolites with a compound key: {len(keys)} ({keys.nunique()} distinct compounds; "
        f"{int(keys.duplicated(keep=False).sum())} features share their compound with another feature)"
    )

    return mapping_df


def _check_gene_id_column(annotation_df: pd.DataFrame, col: str, delimiter: str, kind: str, key: str) -> int:
    """Warn when the configured EC (``kind`` 'ec') or KO ('ko') column is missing or holds no valid
    ID (e.g. KOG IDs in the KO column); returns the number of genes with a valid ID."""
    label = "complete EC numbers" if kind == "ec" else "KEGG KO accessions (K#####)"
    if col not in annotation_df.columns:
        log.warning(f"  {key} '{col}' is not a column of the annotation files: no genes reach KEGG/ModelSEED "
                    f"through it. Columns: {list(annotation_df.columns)}")
        return 0
    n = int(sum(bool(_parse_kegg_gene_ids(c, delimiter, kind)) for c in annotation_df[col]))
    if n == 0:
        log.warning(f"  {key} '{col}' holds no {label}; check datasets.<tx|px>.annotation_columns "
                    f"(leave kegg_id_col empty when the files have no KO column).")
    else:
        log.info(f"  {key} '{col}': {n}/{len(annotation_df)} annotated genes have {label}.")
    return n


def generate_tx_annotation_table(
    raw_data: pd.DataFrame,
    raw_data_dir: str,
    output_dir: str,
    output_filename: str,
    gff_quant_id: str = None,
    gff_annot_id: str = None,
    ec_number_col: str = None,
    kegg_id_col: str = None,
    ec_delimiter: str = ",",
    kegg_id_delimiter: str = ",",
    prefix: str = "tx",
    gff_table: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Generate a merged gene annotation table from all ``*_annotation_table.tsv``
    files found in ``raw_data_dir``.

    The same annotation files/formats serve tx and px data; ``prefix`` selects
    the feature-ID prefix ("tx" or "px") used to match annotations to the data.

    Two gff attribute names control how feature IDs are resolved:

    * ``gff_quant_id`` -- the gff attribute whose values appear as the first
      column of ``counts.csv`` / ``peak-height.csv``.  These become the
      ``gff_annot_id`` values in the annotation table and must match the
      feature IDs in the integrated data matrix.  If the first column of
      ``raw_data`` does not already carry this name it is renamed silently.
    * ``gff_annot_id`` -- the gff attribute whose values appear as the first
      column of the annotation files.  If the first column of any annotation
      file does not already carry this name it is renamed silently.  When this
      differs from ``gff_quant_id``, the GFF3 is used to build a bridge that
      re-keys annotation rows to the quant-data identifier.

    When ``gff_quant_id == gff_annot_id`` (the common case) no GFF3 is
    required; when they differ, ``gff_table`` (``read_gff``) bridges them.

    Both default to the first column header of ``raw_data`` when not supplied.

    Args:
        raw_data (pd.DataFrame): Raw transcriptomics / proteomics data.
        raw_data_dir (str): Directory containing the annotation table files.
        output_dir (str): Output directory for saving the merged annotation table.
        output_filename (str): Filename for the output annotation table.
        gff_quant_id (str): GFF attribute matching the first column of counts.csv.
        gff_annot_id (str): GFF attribute matching the first column of annotation files.
        ec_number_col (str): Exact column header in the annotation file containing EC numbers.
            Required — raises ValueError if not provided.
        kegg_id_col (str, optional): Exact column header in the annotation file containing KEGG
            KO accessions. Leave empty (None) when the annotation files have no KO column
            (e.g. EC-only JGI Phycocosm tables); genes then reach KEGG through EC numbers only.
        ec_delimiter (str): Delimiter used to split multiple EC numbers within a cell (default ',').
        kegg_id_delimiter (str): Delimiter used to split multiple KEGG IDs within a cell (default ',').
        prefix (str): Feature-ID prefix ("tx" or "px").
        gff_table (pd.DataFrame, optional): GFF3 table (``read_gff``); required
            when the two IDs differ.

    Returns:
        pd.DataFrame: Merged annotation table indexed by the feature ID (the
            prefixed ``gff_quant_id``, one row per gene) with all annotation
            columns from every input file.
    """

    if not ec_number_col:
        raise ValueError(
            "ec_number_col must be specified in datasets.tx.annotation_columns.ec_number_col "
            "in data_processing.yml."
        )
    # Fall back to the first column of raw_data when not configured
    fallback = raw_data.columns[0] if not raw_data.empty else "ID"
    gff_quant_id = gff_quant_id or fallback
    gff_annot_id = gff_annot_id or gff_quant_id

    log.info(f"Generating annotation table (prefix='{prefix}')")
    log.info(f"  gff_quant_id: '{gff_quant_id}'")
    log.info(f"  gff_annot_id: '{gff_annot_id}'")
    log.info(f"  ec_number_col: '{ec_number_col}' (delimiter: '{ec_delimiter}')")
    log.info(f"  kegg_id_col: '{kegg_id_col}' (delimiter: '{kegg_id_delimiter}')" if kegg_id_col
             else "  kegg_id_col: none (KEGG links through EC numbers only)")

    # Rename counts.csv first column to gff_quant_id if needed
    if not raw_data.empty and raw_data.columns[0] != gff_quant_id:
        log.info(
            f"  Renaming raw_data first column '{raw_data.columns[0]}' -> '{gff_quant_id}'"
        )
        raw_data = raw_data.rename(columns={raw_data.columns[0]: gff_quant_id})

    # Upfront GFF3 attribute validation (no-op when IDs are identical)
    _validate_gff_attributes(gff_quant_id, gff_annot_id, gff_table)

    # Build the merged annotation table generically
    annotation_df = _process_generic_annotations(
        raw_data_dir=raw_data_dir,
        gff_annot_id=gff_annot_id,
        gff_quant_id=gff_quant_id,
        gff_table=gff_table,
    )

    if not raw_data.empty and not annotation_df.empty:
        _validate_annotation_gene_ids(annotation_df, gff_quant_id, raw_data, prefix)
    else:
        raise ValueError("Either input raw_data or computed annotation_df is empty. Cannot validate gene IDs.")

    # Keyed by the feature ID (the prefixed quant ID), the key of the data and of the integrated table
    annotation_df = annotation_df.set_index(gff_quant_id)
    annotation_df = annotation_df.map(lambda x: str(x).replace('|', ';;') if isinstance(x, str) else x)

    if not annotation_df.empty:
        _check_gene_id_column(annotation_df, ec_number_col, ec_delimiter, "ec", "ec_number_col")
        if kegg_id_col:
            _check_gene_id_column(annotation_df, kegg_id_col, kegg_id_delimiter, "ko", "kegg_id_col")
        if ec_number_col in annotation_df.columns:
            # Complete EC numbers -> live ModelSEED reactions (the gene side of the ModelSEED layer)
            ec_to_rxn = _build_ec_to_rxn(cache_path=Path(output_dir) / "modelseed_reactions.tsv")
            annotation_df["modelseed_rxn"] = [
                ec_cell_to_modelseed_rxns(c, ec_delimiter, ec_to_rxn) for c in annotation_df[ec_number_col]
            ]
            n = int(annotation_df["modelseed_rxn"].notna().sum())
            log.info(f"  {n}/{len(annotation_df)} annotated genes reach a ModelSEED reaction through "
                     f"'{ec_number_col}'.")

    write_integration_file(annotation_df, output_dir, output_filename, indexing=True)

    return annotation_df

DEFAULT_EXCLUDED_KEGG_CATEGORIES = ("Human Diseases", "Organismal Systems", "Drug Development")
GENE_DATASETS = ("tx", "px")  # datasets whose genes define genome support for KEGG/ModelSEED terms
# analysis.annotation defaults (analysis.yml)
ANNOTATION_DEFAULTS = {
    "go_propagation": True,
    "exclude_kegg_categories": list(DEFAULT_EXCLUDED_KEGG_CATEGORIES),
    "require_genome_support": True,
}


def _has_annotation(frame: pd.DataFrame) -> pd.Series:
    """Rows with at least one non-missing value ('Unassigned', '' and NaN are missing)."""
    if frame.shape[1] == 0:
        return pd.Series(False, index=frame.index)
    values = frame.astype(object)
    return (values.notna() & ~values.isin(["Unassigned", ""])).any(axis=1)


def annotate_integrated_features(
    integrated_data: pd.DataFrame,
    datasets: List = None,
    output_dir: str = None,
    cache_dir: str = None,
    output_filename: str = None,
    annotation_config: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Build a combined annotation dataframe for integrated features from multiple datasets.

    Steps: join every dataset's annotation table (columns prefixed ``<dataset>_``);
    propagate GO terms to their ancestors (``go_propagation``); add the two shared
    cross-omic layers -- KEGG pathway/module/reaction (``add_kegg_pathway_annotations``) and
    ModelSEED reaction / MetaCyc pathway / SEED subsystem (``add_modelseed_annotations``);
    then keep only organism-relevant terms (``exclude_kegg_categories`` for KEGG maps,
    ``require_genome_support`` for every level of both layers; see ``filter_kegg_annotations``
    and ``filter_by_genome_support``).

    Genes/proteins reach both layers through their EC numbers (and KO accessions for KEGG);
    metabolites through the compound of their best library hit (``<ds>_kegg_compound``,
    ``<ds>_modelseed_id``, written by ``generate_mx_annotation_table``).

    Parameters
    ----------
    integrated_data : pd.DataFrame
        Its index lists the (dataset-prefixed) features to annotate: every feature the explorer
        tests, i.e. the integrated features and all features of each dataset's ``log_data``.
    datasets : List, optional
        List of dataset objects with annotation_table attributes
    output_dir : str, optional
        Directory to save the annotation results
    cache_dir : str
        Project cache directory (ModelSEED, KEGG and GO downloads)
    output_filename : str, default "integrated_features_annotated"
        Filename for the output annotation table
    annotation_config : dict, optional
        ``analysis.annotation`` (keys of ``ANNOTATION_DEFAULTS``).

    Returns
    -------
    pd.DataFrame
        Combined annotation dataframe with columns for each annotation type
        and one row per feature of ``integrated_data``'s index. Text columns use
        'Unassigned' for missing values; numeric columns (``mx_mz``, ``mx_rt``,
        ``mx_library_score``) stay numeric (NaN) and ``mx_compound_key`` is ''.
    """
    from tools import annotation_types as annot

    cfg = {**ANNOTATION_DEFAULTS, **(annotation_config or {})}
    cache_dir = Path(cache_dir) if cache_dir else None

    all_features = integrated_data.index.tolist()
    log.info(f"Annotating {len(all_features)} features (integrated and tested features)")

    final_annotation_df = pd.DataFrame(index=all_features)
    final_annotation_df.index.name = 'feature_id'

    dataset_stats = {}

    # Prefixed source columns of the shared layers (after joining, e.g. tx_EC, mx_kegg_compound)
    ec_delimiters: Dict[str, str] = {}
    kegg_id_delimiters: Dict[str, str] = {}
    compound_cols: List[str] = []      # mx KEGG compound IDs
    cpd_cols: List[str] = []           # mx ModelSEED compound IDs
    rxn_cols: List[str] = []           # tx/px ModelSEED reactions
    # Full tx/px annotation tables (every annotated gene, measured or not) for genome support
    genome_frames: List[pd.DataFrame] = []

    if datasets is not None:
        for dataset in datasets:
            if hasattr(dataset, 'annotation_table') and dataset.annotation_table is not None:
                log.info(f"Processing annotation table for {dataset.dataset_name}")

                ann_table = dataset.annotation_table.copy()
                ann_table.columns = [f"{dataset.dataset_name}_{col}" for col in ann_table.columns]

                matches = ann_table.index.intersection(all_features)

                dataset_features = [f for f in all_features if f.startswith(f"{dataset.dataset_name}_")]

                dataset_stats[dataset.dataset_name] = {
                    'total_features_in_integrated': len(dataset_features),
                    'total_annotations_available': len(ann_table),
                    'features_with_annotations': len(matches),
                    'annotation_columns': len(ann_table.columns)
                }

                final_annotation_df = final_annotation_df.join(ann_table, how='left')

                log.info(f"  Dataset features in integrated data: {len(dataset_features)}")
                log.info(f"  Annotation records available: {len(ann_table)}")
                log.info(f"  Features with annotations: {len(matches)}")
                log.info(f"  Annotation columns added: {len(ann_table.columns)}")

                ds_name = dataset.dataset_name
                ds_ec, ds_ko, ds_rxn = {}, {}, []
                if getattr(dataset, 'ec_number_col', None):
                    c = f"{ds_name}_{dataset.ec_number_col}"
                    if c in ann_table.columns:
                        ds_ec[c] = getattr(dataset, "ec_delimiter", ",") or ","
                if getattr(dataset, 'kegg_id_col', None):
                    c = f"{ds_name}_{dataset.kegg_id_col}"
                    if c in ann_table.columns:
                        ds_ko[c] = getattr(dataset, "kegg_id_delimiter", ",") or ","
                if f"{ds_name}_modelseed_rxn" in ann_table.columns:
                    ds_rxn.append(f"{ds_name}_modelseed_rxn")
                for col, out in ((f"{ds_name}_kegg_compound", compound_cols), (f"{ds_name}_modelseed_id", cpd_cols)):
                    if col in ann_table.columns:
                        out.append(col)
                ec_delimiters.update(ds_ec)
                kegg_id_delimiters.update(ds_ko)
                rxn_cols.extend(ds_rxn)
                if ds_name in GENE_DATASETS:
                    genome_frames.append(ann_table[list(dict.fromkeys([*ds_ec, *ds_ko, *ds_rxn]))])

    dataset_names = [d.dataset_name for d in datasets] if datasets is not None else []

    # GO true-path propagation (ancestors over is_a and part_of, namespace roots excluded)
    go_cols = annot.go_term_columns(final_annotation_df.columns, dataset_names)
    if not cfg["go_propagation"]:
        log.info("GO propagation disabled (analysis.annotation.go_propagation: false).")
    elif not go_cols:
        log.info("GO propagation: no GO term columns in the annotation tables.")
    else:
        obo_path = fetch_go_basic_obo(cache_dir) if cache_dir else None
        if obo_path is None:
            log.warning("GO propagation skipped: go-basic.obo is not available.")
        else:
            final_annotation_df = propagate_go_annotations(final_annotation_df, go_cols, parse_go_obo(obo_path))

    # Shared layer 1: KEGG pathway / module / reaction
    final_annotation_df = add_kegg_pathway_annotations(
        final_annotation_df,
        cache_dir=cache_dir,
        compound_cols=compound_cols,
        ec_cols=ec_delimiters or None,
        ko_cols=kegg_id_delimiters or None,
    )

    # Shared layer 2: ModelSEED reaction / MetaCyc pathway / SEED subsystem
    modelseed_lookups = None
    if cache_dir is not None and (rxn_cols or cpd_cols):
        modelseed_lookups = modelseed_term_lookups(cache_dir)
        final_annotation_df = add_modelseed_annotations(
            final_annotation_df, cache_dir, rxn_cols=rxn_cols, cpd_cols=cpd_cols, lookups=modelseed_lookups)

    # Organism relevance: KEGG BRITE categories, then genome support for both layers
    final_annotation_df = filter_kegg_annotations(
        final_annotation_df,
        cache_dir=cache_dir,
        exclude_categories=cfg["exclude_kegg_categories"],
    )
    if not cfg["require_genome_support"]:
        log.info("Genome-support filter disabled (analysis.annotation.require_genome_support: false).")
    elif not genome_frames:
        log.info("Genome-support filter skipped: the run has no tx/px dataset.")
    else:
        genome_df = pd.concat(genome_frames, ignore_index=True)
        support = kegg_genome_support(genome_df, ec_delimiters, kegg_id_delimiters, cache_dir=cache_dir)
        if modelseed_lookups is not None:
            support.update(modelseed_genome_support(genome_df, rxn_cols, modelseed_lookups))
        if not any(support.values()):
            log.warning("Genome-support filter skipped: no tx/px gene links to any KEGG or ModelSEED term "
                        "(check datasets.<tx|px>.annotation_columns).")
        else:
            levels = [lv for lv in (*KEGG_LEVELS, *MODELSEED_LEVELS) if lv["col"] in support]
            final_annotation_df = filter_by_genome_support(final_annotation_df, support, levels)

    log_annotation_coverage(final_annotation_df, title="Shared KEGG and ModelSEED annotation coverage by data type")

    # 'Unassigned' for text columns; numeric columns (m/z, RT, library score) stay numeric
    # and compound keys are '' when unannotated
    key_cols = [c for c in final_annotation_df.columns if str(c).endswith("_compound_key")]
    numeric_cols = [c for c in final_annotation_df.columns
                    if pd.api.types.is_numeric_dtype(final_annotation_df[c]) and final_annotation_df[c].notna().any()]
    text_cols = [c for c in final_annotation_df.columns if c not in key_cols and c not in numeric_cols]
    final_annotation_df[text_cols] = final_annotation_df[text_cols].fillna('Unassigned')
    final_annotation_df[key_cols] = final_annotation_df[key_cols].fillna('')

    final_annotation_df = final_annotation_df.reset_index()

    n_features = len(final_annotation_df)
    n_annotation_cols = len(final_annotation_df.columns) - 1
    # Measured m/z and RT describe every metabolite feature; they are not annotations
    measured = {f"{ds}_{c}" for ds in dataset_names for c in ("mz", "rt", *MX_FORMULA_COLUMNS)}
    annotation_cols = [c for c in final_annotation_df.columns[1:] if c not in measured]

    non_unassigned_mask = _has_annotation(final_annotation_df[annotation_cols])
    n_annotated_features = non_unassigned_mask.sum()

    log.info(f"Overall annotation summary:")
    log.info(f"  Total features: {n_features}")
    log.info(f"  Features with annotations: {n_annotated_features}")
    log.info(f"  Features without annotations: {n_features - n_annotated_features}")
    log.info(f"  Total annotation columns: {n_annotation_cols}")

    if dataset_stats:
        log.info(f"Dataset-specific annotation summaries:")
        for dataset_name, stats in dataset_stats.items():
            dataset_features = [f for f in all_features if f.startswith(f"{dataset_name}_")]
            if dataset_features:
                dataset_feature_indices = final_annotation_df[
                    final_annotation_df['feature_id'].isin(dataset_features)
                ].index

                dataset_annotation_cols = [col for col in annotation_cols
                                           if col.startswith(f"{dataset_name}_")]

                if dataset_annotation_cols:
                    dataset_annotated_count = _has_annotation(
                        final_annotation_df.loc[dataset_feature_indices, dataset_annotation_cols]
                    ).sum()
                else:
                    dataset_annotated_count = 0

                any_annotated_count = _has_annotation(
                    final_annotation_df.loc[dataset_feature_indices, annotation_cols]
                ).sum()

                annotation_rate = (dataset_annotated_count / len(dataset_features)) * 100 if dataset_features else 0

                log.info(f"  {dataset_name}:")
                log.info(f"    Features in integrated data: {len(dataset_features)}")
                log.info(f"    Features with {dataset_name} annotations: {dataset_annotated_count} ({annotation_rate:.1f}%)")
                log.info(f"    Features with any annotations: {any_annotated_count}")
                log.info(f"    Annotation columns for {dataset_name}: {len(dataset_annotation_cols)}")

    if output_dir:
        write_integration_file(
            data=final_annotation_df,
            output_dir=output_dir,
            filename=output_filename,
            indexing=False
        )

    return final_annotation_df

def split_list_cell(
    cell,
    delimiter: str = ";",
    drop_sentinel: Optional[str] = None,
    keep_empty: bool = True,
) -> List[str]:
    """
    Split a delimited cell into a list of tokens.

    - delimiter: character to split on (';' or ',').
    - drop_sentinel: if set (e.g. 'Unassigned'), tokens matching it
      (case-insensitive) are dropped.
    - keep_empty: if True, preserves empty slots in the output (needed
      for structure-preserving mappings like InChIKey -> KEGG ID -> pathway,
      where position across columns must line up). Set False for columns
      like tx_kegg_ec where we just want a deduplicated set.
    """
    if pd.isna(cell):
        return []
    tokens = [part.strip() for part in str(cell).split(delimiter)]
    if drop_sentinel is not None:
        tokens = [t for t in tokens if t.lower() != drop_sentinel.lower()]
    if not keep_empty:
        tokens = [t for t in tokens if t]
    return tokens

def fetch_kegg_links_batch(
    ids: List[str],
    prefix: str,
    session: requests.Session,
    target: str = "pathway",
    timeout: int = 10,
    retries: int = 3,
    backoff: float = 1.0,
) -> Dict[str, List[str]]:
    """
    Query KEGG REST 'link' API for a batch (<=10) of KEGG IDs sharing the
    same db prefix (e.g. 'cpd:', 'ec:', 'ko:') and return
    {id_without_prefix: [target_id, ...]}.

    IDs with no links map to []. If KEGG rejects the batch as malformed
    (HTTP 400) the IDs are retried one at a time so a single bad ID does not
    blank out the rest of the batch; an ID rejected on its own maps to [].
    On a network/server failure the batch's IDs are *omitted* from the
    result so they are not cached as empty and get retried on the next run.
    """
    result: Dict[str, List[str]] = {i: [] for i in ids}
    query = "+".join(f"{prefix}{i}" for i in ids)

    KEGG_LINK_URL = "https://rest.kegg.jp/link/{target}/{query}"
    url = KEGG_LINK_URL.format(target=target, query=query)

    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code == 404:
                # No links found for any ID in this batch
                return result
            if resp.status_code == 400:
                if len(ids) > 1:
                    split: Dict[str, List[str]] = {}
                    for single in ids:
                        split.update(fetch_kegg_links_batch(
                            [single], prefix, session, target=target,
                            timeout=timeout, retries=retries, backoff=backoff,
                        ))
                    return split
                log.warning(f"KEGG rejected ID '{prefix}{ids[0]}' (HTTP 400); treating as unmapped.")
                return result
            resp.raise_for_status()
            for line in resp.text.strip().splitlines():
                if not line:
                    continue
                source_entry, target_entry = line.split("\t")
                key = source_entry.split(":", 1)[1]
                result.setdefault(key, []).append(target_entry)
            return result
        except (requests.RequestException, ValueError) as exc:
            if attempt == retries:
                log.warning(
                    f"Warning: failed to fetch '{target}' links for batch {ids} after {retries} attempts "
                    f"(not cached; will retry next run): {exc}"
                )
                return {}
            time.sleep(backoff * attempt)
    return result


def build_kegg_link_lookup(
    ids: List[str],
    prefix: str,
    target: str = "pathway",
    delay: float = 0.2,
    batch_size: int = 10,
    cache_path: Optional[Union[str, Path]] = None,
) -> Dict[str, List[str]]:
    """Batch-query the KEGG link API for IDs not already in cache."""

    def fetch_missing(missing_ids: List[str]) -> Dict[str, List[str]]:
        lookup: Dict[str, List[str]] = {}
        with requests.Session() as session:
            session.headers.update({"User-Agent": "kegg-link-lookup/1.0"})
            desc = f"Fetching KEGG {target} links ({prefix.rstrip(':')})"
            for i in tqdm(range(0, len(missing_ids), batch_size), desc=desc, unit="batch"):
                chunk = missing_ids[i : i + batch_size]
                lookup.update(fetch_kegg_links_batch(chunk, prefix, session, target=target))
                time.sleep(delay)
        return lookup

    return get_cached_lookup(ids, cache_path, fetch_missing)

def fetch_kegg_list_cached(
    db: str,
    cache_path: Optional[Union[str, Path]] = None,
    timeout: int = 30,
    retries: int = 3,
    backoff: float = 1.0,
    refresh: bool = False,
) -> Dict[str, str]:
    """
    Fetch a full KEGG ``list/<db>`` table (e.g. 'pathway', 'module',
    'reaction') as {bare_id: name}, using a cached copy if available.
    This is a single bulk API call, so caching is all-or-nothing.

    IDs are stored without a db prefix ('map00010', 'M00001', 'R00001').
    For reactions KEGG returns 'name1; name2; equation'; only the first
    name is kept.  Any ';' left in a name is replaced with ',' because ';'
    is the multi-value separator in the annotation table.

    ``refresh=True`` ignores the cached copy and re-downloads the list
    (used when an ID is missing from a stale cache).
    """
    cache = {} if refresh else load_json_cache(cache_path)
    if cache:
        return cache

    url = f"https://rest.kegg.jp/list/{db}"
    with requests.Session() as session:
        session.headers.update({"User-Agent": f"kegg-{db}-name-lookup/1.0"})
        for attempt in range(1, retries + 1):
            try:
                resp = session.get(url, timeout=timeout)
                resp.raise_for_status()
                names: Dict[str, str] = {}
                for line in resp.text.strip().splitlines():
                    if "\t" not in line:
                        continue
                    entry_id, name = line.split("\t", 1)
                    if db == "reaction":
                        name = name.split("; ")[0]
                    names[_strip_kegg_prefix(entry_id)] = name.replace(";", ",").strip()
                save_json_cache(cache_path, names)
                return names
            except (requests.RequestException, ValueError) as exc:
                if attempt == retries:
                    log.warning(f"Failed to fetch KEGG {db} names after {retries} attempts: {exc}")
                    return {}
                time.sleep(backoff * attempt)
    return {}


# KEGG link/pathway returns organism-agnostic reference maps ("path:map00860")
# alongside KO-/EC-specific copies of the same map ("path:ko00860",
# "path:ec00860"). Collapse everything to "path:map#####" so transcripts,
# proteins and metabolites land on identical pathway IDs.
_KEGG_PATHWAY_ID_RE = re.compile(r"^(?:path:)?[a-z]{2,4}(\d{5})$")
_KO_ID_RE = re.compile(r"^K\d{5}$")
_EC_ID_RE = re.compile(r"^\d+\.\d+\.\d+\.n?\d+$")  # complete ECs only; partial (x.x.x.-) never link to pathways

# Cofactor / currency compounds that participate in hundreds to thousands of
# KEGG reactions (water alone is in >4,000) and in nearly every pathway map.
# Linking a detected metabolite to every such pathway, module or reaction would
# connect it to nearly every gene, so these compounds are skipped at all levels.
KEGG_CURRENCY_COMPOUNDS = frozenset({
    "C00001",  # H2O
    "C00002",  # ATP
    "C00003",  # NAD+
    "C00004",  # NADH
    "C00005",  # NADPH
    "C00006",  # NADP+
    "C00007",  # O2
    "C00008",  # ADP
    "C00009",  # Orthophosphate
    "C00010",  # CoA
    "C00011",  # CO2
    "C00013",  # Diphosphate
    "C00014",  # NH3
    "C00015",  # UDP
    "C00016",  # FAD
    "C00020",  # AMP
    "C00027",  # H2O2
    "C00028",  # Acceptor
    "C00030",  # Reduced acceptor
    "C00035",  # GDP
    "C00044",  # GTP
    "C00080",  # H+
    "C00138",  # Reduced ferredoxin
    "C00139",  # Oxidized ferredoxin
    "C01352",  # FADH2
})

# Annotation levels written by add_kegg_pathway_annotations:
#   target  -> KEGG link/list database name
#   col     -> output ID column
#   name_col-> output name column
KEGG_LEVELS = (
    {"target": "pathway",  "col": "kegg_pathway",  "name_col": "kegg_pathway_name"},
    {"target": "module",   "col": "kegg_module",   "name_col": "kegg_module_name"},
    {"target": "reaction", "col": "kegg_reaction", "name_col": "kegg_reaction_name"},
)


def _strip_kegg_prefix(kegg_id: str) -> str:
    """'md:M00001' -> 'M00001', 'rn:R00351' -> 'R00351', 'path:map00010' -> 'map00010'."""
    return str(kegg_id).strip().split(":", 1)[-1]


def _to_kegg_map_pathway(pathway_id: str) -> Optional[str]:
    """Normalize a KEGG pathway ID (path:ko00860, ec00860, map00860, ...) to 'path:map00860'."""
    m = _KEGG_PATHWAY_ID_RE.match(str(pathway_id).strip())
    return f"path:map{m.group(1)}" if m else None


def _dedupe_map_pathways(pathway_ids) -> List[str]:
    """Normalize pathway IDs to path:map##### and deduplicate, preserving order."""
    return list(dict.fromkeys(p for p in (_to_kegg_map_pathway(x) for x in pathway_ids) if p))


def _normalize_kegg_target_ids(target: str, ids) -> List[str]:
    """Normalize linked IDs for a level: map##### for pathways, bare M#####/R##### otherwise."""
    if target == "pathway":
        return _dedupe_map_pathways(ids)
    return list(dict.fromkeys(_strip_kegg_prefix(i) for i in ids if i))


def _parse_kegg_gene_ids(cell, delimiter: str, kind: str) -> List[str]:
    """
    Parse an EC or KO annotation cell into bare KEGG IDs.

    Splits on the configured ``delimiter`` *and* on ';;' (the separator used
    when duplicate annotation rows are collapsed and when '|' is replaced in
    generate_tx_annotation_table), strips 'EC:'/'ko:'-style prefixes, and
    drops tokens that are not valid complete EC numbers / KO accessions
    (e.g. 'EC:1.1.1.-', 'Unassigned'), which KEGG either rejects or never links.
    """
    if cell is None or (not isinstance(cell, (list, tuple)) and pd.isna(cell)):
        return []
    seps = {";;"}
    if delimiter:
        seps.add(delimiter)
    pattern = "|".join(re.escape(s) for s in sorted(seps, key=len, reverse=True))
    valid = _EC_ID_RE if kind == "ec" else _KO_ID_RE
    out: List[str] = []
    for tok in re.split(pattern, str(cell)):
        tok = tok.strip()
        if ":" in tok:
            tok = tok.split(":", 1)[1].strip()
        if kind == "ko":
            tok = tok.upper()
        if valid.match(tok):
            out.append(tok)
    return list(dict.fromkeys(out))


def _as_col_delimiters(cols, default_delimiter: str = ",") -> Dict[str, str]:
    """Accept a column name, a list of names, or a {column: delimiter} dict."""
    if not cols:
        return {}
    if isinstance(cols, str):
        return {cols: default_delimiter}
    if isinstance(cols, dict):
        return {c: (d or default_delimiter) for c, d in cols.items()}
    return {c: default_delimiter for c in cols}


def get_ec_and_ko_ids(
    row: pd.Series,
    ec_cols: Union[str, List[str], Dict[str, str], None] = None,
    ko_cols: Union[str, List[str], Dict[str, str], None] = None,
) -> Tuple[List[str], List[str]]:
    """
    Return (ec_ids, ko_ids) for a row, collected from *all* given EC and KO
    columns (e.g. tx_ and px_ columns). Each argument may be a column name, a
    list of names, or a {column: delimiter} dict built from the dataset config.
    IDs are returned bare (no 'EC:'/'ko:' prefix) and deduplicated.
    """
    def _collect(cols, kind: str) -> List[str]:
        ids: List[str] = []
        for c, delim in _as_col_delimiters(cols).items():
            ids += _parse_kegg_gene_ids(row.get(c), delim, kind)
        return list(dict.fromkeys(ids))

    return _collect(ec_cols, "ec"), _collect(ko_cols, "ko")


def add_kegg_link_column(
    df: pd.DataFrame,
    target: str,
    out_col: str,
    compound_cols: Union[str, List[str], None] = None,
    ec_cols: Union[str, List[str], Dict[str, str], None] = None,
    ko_cols: Union[str, List[str], Dict[str, str], None] = None,
    exclude_compounds: Optional[set] = None,
    sep: str = ";",
    delay: float = 0.2,
    batch_size: int = 10,
    cache_dir: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """
    Assign one KEGG annotation level (``target`` = 'pathway', 'module' or
    'reaction') to every feature and write it to ``out_col``.

    Each row's IDs are the union of what KEGG links to:
      * its KEGG compound IDs in ``compound_cols`` (metabolites; ';'-separated),
        minus any in ``exclude_compounds``,
      * its EC numbers in ``ec_cols`` and KO accessions in ``ko_cols``
        (genes/proteins).
    Pathways are normalized to ``path:map#####``; modules and reactions to
    bare ``M#####`` / ``R#####``. Rows with nothing linked are left as None.

    Lookups use the KEGG REST link API in batches and are cached per source
    and level in ``cache_dir`` (``kegg_<cpd|ec|ko>_to_<target>.json``).
    """
    df = df.copy()
    cache_dir = Path(cache_dir) if cache_dir else None
    exclude_compounds = set(exclude_compounds or ())

    def _cache(src: str) -> Optional[Path]:
        return cache_dir / f"kegg_{src}_to_{target}.json" if cache_dir else None

    def _lookup(ids_per_row: List[List[str]], prefix: str, src: str) -> Dict[str, List[str]]:
        all_ids = sorted({i for ids in ids_per_row for i in ids})
        if not all_ids:
            return {}
        return build_kegg_link_lookup(all_ids, prefix=prefix, target=target,
                                      delay=delay, batch_size=batch_size, cache_path=_cache(src))

    compound_cols = [compound_cols] if isinstance(compound_cols, str) else list(compound_cols or [])
    compound_cols = [c for c in compound_cols if c in df.columns]
    cpd_lists = [
        list(dict.fromkeys(c for col in compound_cols
                           for c in split_list_cell(row[col], delimiter=";", drop_sentinel="Unassigned",
                                                    keep_empty=False)
                           if c not in exclude_compounds))
        for _, row in df[compound_cols].iterrows()
    ] if compound_cols else [[] for _ in range(len(df))]

    if ec_cols or ko_cols:
        pairs = [get_ec_and_ko_ids(row, ec_cols, ko_cols) for _, row in df.iterrows()]
        ec_lists = [p[0] for p in pairs]
        ko_lists = [p[1] for p in pairs]
    else:
        ec_lists = ko_lists = [[] for _ in range(len(df))]

    cpd_lookup = _lookup(cpd_lists, "cpd:", "cpd")
    ec_lookup = _lookup(ec_lists, "ec:", "ec")
    ko_lookup = _lookup(ko_lists, "ko:", "ko")

    def _row(cpds, ecs, kos) -> Optional[str]:
        raw = [t for i in cpds for t in (cpd_lookup.get(i) or [])]
        raw += [t for i in ecs for t in (ec_lookup.get(i) or [])]
        raw += [t for i in kos for t in (ko_lookup.get(i) or [])]
        ids = _normalize_kegg_target_ids(target, raw)
        return sep.join(ids) if ids else None

    df[out_col] = [_row(c, e, k) for c, e, k in zip(cpd_lists, ec_lists, ko_lists)]
    return df


def add_kegg_name_column(
    df: pd.DataFrame,
    id_col: str,
    new_col: str,
    target: str,
    sep: str = ";",
    cache_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """
    Add a name column parallel to ``id_col`` (same order and ``sep``) using
    the KEGG ``list/<target>`` table. Unknown IDs get an empty name so the
    positions in the ID and name columns still line up.
    """
    df = df.copy()
    names = fetch_kegg_list_cached(target, cache_path=cache_path)

    # The name list is cached all-or-nothing; if KEGG has added entries since
    # it was cached, refetch once so new IDs get names.
    ids = {_strip_kegg_prefix(t) for cell in df[id_col].dropna() for t in str(cell).split(sep) if t}
    if names and cache_path and any(i not in names for i in ids):
        log.info(f"KEGG {target} name cache is missing {sum(i not in names for i in ids)} ID(s); refreshing.")
        names = fetch_kegg_list_cached(target, cache_path=cache_path, refresh=True) or names

    def _name(kegg_id: str) -> str:
        bare = _strip_kegg_prefix(kegg_id)
        if bare in names:
            return names[bare]
        m = re.match(r"^[a-z]+(\d{5})$", bare)  # ko00010 / eco00010 -> map00010
        return names.get(f"map{m.group(1)}", "") if (m and target == "pathway") else ""

    def _cell(cell) -> Optional[str]:
        if cell is None or pd.isna(cell) or not str(cell):
            return None
        return sep.join(_name(t) for t in str(cell).split(sep))

    df[new_col] = df[id_col].apply(_cell)
    return df


def add_kegg_pathway_annotations(
    df: pd.DataFrame,
    cache_dir: Optional[Union[str, Path]] = None,
    compound_cols: Optional[List[str]] = None,
    ec_cols: Union[List[str], Dict[str, str], None] = None,
    ko_cols: Union[List[str], Dict[str, str], None] = None,
    levels: Tuple[dict, ...] = KEGG_LEVELS,
    exclude_compounds: Optional[set] = KEGG_CURRENCY_COMPOUNDS,
    delay: float = 0.2,
    batch_size: int = 10,
) -> pd.DataFrame:
    """
    Full KEGG annotation pipeline, wired for cached API calls. For every
    feature it assigns three nested levels of KEGG annotation:

      * ``kegg_pathway``  / ``kegg_pathway_name``  - reference pathway maps (path:map#####),
        including the global/overview maps such as map01100 "Metabolic pathways"
      * ``kegg_module``   / ``kegg_module_name``   - KEGG modules (M#####), e.g. M00001 glycolysis
      * ``kegg_reaction`` / ``kegg_reaction_name`` - KEGG reactions (R#####)

    Metabolites reach each level through the KEGG compound IDs of their best library hit
    (``compound_cols``, e.g. ``mx_kegg_compound``); genes/proteins through the union of their EC
    numbers and KO accessions. Both routes write into the same columns, so every data type
    shares one ID space per level.

    Cofactor/currency compounds (``exclude_compounds``, default
    KEGG_CURRENCY_COMPOUNDS) are not linked at any level (pathway, module,
    reaction), where they would otherwise connect a metabolite to nearly every gene.

    Parameters
    ----------
    compound_cols : list of str, optional
        Prefixed column name(s) holding ';'-separated KEGG compound IDs (e.g. 'mx_kegg_compound').
    ec_cols : list of str or {column: delimiter}, optional
        Prefixed column name(s) containing EC numbers (e.g. {'tx_EC': ','}).
    ko_cols : list of str or {column: delimiter}, optional
        Prefixed column name(s) containing KEGG KO accessions (e.g. {'tx_KEGG_ko': ','}).
    levels : tuple of dict
        Which levels to compute (see KEGG_LEVELS).
    """
    df = df.copy()
    cache_dir = Path(cache_dir) if cache_dir else None

    compound_cols = [c for c in (compound_cols or []) if c in df.columns]
    ec_cols = {c: d for c, d in _as_col_delimiters(ec_cols).items() if c in df.columns}
    ko_cols = {c: d for c, d in _as_col_delimiters(ko_cols).items() if c in df.columns}

    if not (compound_cols or ec_cols or ko_cols):
        log.warning("KEGG annotation: no KEGG compound, EC, or KO columns provided; skipping KEGG annotation.")
        return df
    log.info(f"KEGG annotation: compound column(s) {compound_cols}, EC column(s) {list(ec_cols)}, "
             f"KO column(s) {list(ko_cols)}")

    prefixes = df.index.to_series().astype(str).str.split("_", n=1).str[0]
    for level in levels:
        target, col, name_col = level["target"], level["col"], level["name_col"]
        df = add_kegg_link_column(
            df, target=target, out_col=col,
            compound_cols=compound_cols,
            ec_cols=ec_cols, ko_cols=ko_cols,
            exclude_compounds=exclude_compounds,
            delay=delay, batch_size=batch_size, cache_dir=cache_dir,
        )
        df = add_kegg_name_column(
            df, id_col=col, new_col=name_col, target=target,
            cache_path=cache_dir / f"kegg_{target}_names.json" if cache_dir else None,
        )
        counts = df[col].notna().groupby(prefixes).sum().to_dict()
        n_terms = df[col].dropna().str.split(";").explode().nunique()
        log.info(f"KEGG annotation: {col}: {n_terms} distinct terms; features annotated by dataset: {counts}")

    return df

# -----------------------------------------------------------------------------
# Organism relevance of KEGG terms: BRITE pathway categories and genome support
# -----------------------------------------------------------------------------

KEGG_BRITE_PATHWAY_URL = "https://rest.kegg.jp/get/br:br08901/json"


def parse_kegg_pathway_hierarchy(brite: dict) -> Dict[str, str]:
    """
    KEGG BRITE br08901 (pathway map hierarchy) JSON -> ``{'map#####': top-level category}``,
    e.g. ``{'map00010': 'Metabolism', 'map04714': 'Organismal Systems'}``.
    """
    out: Dict[str, str] = {}

    def _clean(name: str) -> str:
        return re.sub(r"^\d{5}\s+", "", re.sub(r"<[^>]+>", "", str(name))).strip()

    def _walk(node: dict, top: Optional[str]) -> None:
        for child in node.get("children") or []:
            name = str(child.get("name", ""))
            leaf = re.match(r"^(\d{5})\s", name)
            if leaf and not child.get("children"):
                if top is not None:
                    out[f"map{leaf.group(1)}"] = top
            else:
                _walk(child, top if top is not None else _clean(name))

    _walk(brite, None)
    return out


def fetch_kegg_pathway_categories_cached(
    cache_path: Optional[Union[str, Path]] = None,
    timeout: int = 30,
    retries: int = 3,
    backoff: float = 1.0,
) -> Dict[str, str]:
    """
    ``{'map#####': top-level BRITE category}`` from KEGG BRITE br08901, using the
    cached copy (``kegg_pathway_categories.json``) when available. Returns {} when
    KEGG cannot be reached (nothing is cached then).
    """
    cache = load_json_cache(cache_path)
    if cache:
        return cache
    with requests.Session() as session:
        session.headers.update({"User-Agent": "kegg-brite-lookup/1.0"})
        for attempt in range(1, retries + 1):
            try:
                resp = session.get(KEGG_BRITE_PATHWAY_URL, timeout=timeout)
                resp.raise_for_status()
                categories = parse_kegg_pathway_hierarchy(resp.json())
                if categories:
                    save_json_cache(cache_path, categories)
                return categories
            except (requests.RequestException, ValueError) as exc:
                if attempt == retries:
                    log.warning(f"Failed to fetch KEGG pathway hierarchy (br08901) after {retries} attempts: {exc}")
                    return {}
                time.sleep(backoff * attempt)
    return {}


def drop_terms(
    df: pd.DataFrame,
    col: str,
    name_col: Optional[str],
    drop: Callable[[str], bool],
    sep: str = ";",
) -> Tuple[pd.DataFrame, set, int]:
    """
    Remove every term in ``col`` for which ``drop(term)`` is true, together with its
    aligned name in ``name_col``. Cells left without terms become None.

    Returns ``(df, removed_terms, removed_assignments)``.
    """
    removed: set = set()
    n_assignments = 0
    if col not in df.columns:
        return df, removed, n_assignments
    df = df.copy()
    has_names = bool(name_col) and name_col in df.columns
    new_ids, new_names = [], []
    for ids_cell, names_cell in zip(df[col], df[name_col] if has_names else [None] * len(df)):
        if not isinstance(ids_cell, str) or not ids_cell:
            new_ids.append(ids_cell)
            new_names.append(names_cell)
            continue
        ids = ids_cell.split(sep)
        names = names_cell.split(sep) if isinstance(names_cell, str) else None
        flags = [drop(t) for t in ids]
        keep = [i for i, flagged in enumerate(flags) if not flagged]
        dropped = [t for t, flagged in zip(ids, flags) if flagged]
        removed.update(dropped)
        n_assignments += len(dropped)
        if not keep:
            new_ids.append(None)
            new_names.append(None)
            continue
        new_ids.append(sep.join(ids[i] for i in keep))
        new_names.append(sep.join(names[i] for i in keep) if names and len(names) == len(ids) else names_cell)
    df[col] = new_ids
    if has_names:
        df[name_col] = new_names
    return df, removed, n_assignments


def kegg_genome_support(
    genome_df: pd.DataFrame,
    ec_cols: Dict[str, str],
    ko_cols: Dict[str, str],
    cache_dir: Optional[Union[str, Path]] = None,
    levels: Tuple[dict, ...] = KEGG_LEVELS,
    delay: float = 0.2,
    batch_size: int = 10,
) -> Dict[str, set]:
    """
    ``{level column: term IDs}`` of every KEGG pathway / module / reaction linked (via
    EC numbers and KO accessions) to at least one gene or protein in ``genome_df``,
    the full tx/px annotation tables (all annotated genes, measured or not). IDs are
    normalized as in ``add_kegg_link_column`` (``path:map#####``, ``M#####``, ``R#####``).
    """
    ec_cols = {c: d for c, d in (ec_cols or {}).items() if c in genome_df.columns}
    ko_cols = {c: d for c, d in (ko_cols or {}).items() if c in genome_df.columns}
    support: Dict[str, set] = {level["col"]: set() for level in levels}
    if genome_df.empty or not (ec_cols or ko_cols):
        return support
    for level in levels:
        linked = add_kegg_link_column(
            genome_df, target=level["target"], out_col="_linked", ec_cols=ec_cols, ko_cols=ko_cols,
            delay=delay, batch_size=batch_size, cache_dir=cache_dir,
        )["_linked"]
        support[level["col"]] = {t for cell in linked.dropna() for t in str(cell).split(";") if t}
    return support


def filter_kegg_annotations(
    df: pd.DataFrame,
    cache_dir: Optional[Union[str, Path]] = None,
    exclude_categories=DEFAULT_EXCLUDED_KEGG_CATEGORIES,
    levels: Tuple[dict, ...] = KEGG_LEVELS,
) -> pd.DataFrame:
    """
    Remove KEGG pathway maps whose top-level KEGG BRITE br08901 category is in
    ``exclude_categories`` (e.g. Human Diseases, Organismal Systems, Drug Development) from
    ``kegg_pathway`` / ``kegg_pathway_name``. A metabolite links to every map that contains it,
    so animal physiology and disease maps otherwise appear for any organism. Genome support
    (both layers) is ``filter_by_genome_support``.

    Logs how many terms (and feature assignments) were removed.
    """
    if isinstance(exclude_categories, str):
        exclude_categories = [exclude_categories]
    excluded = {str(c).strip().casefold() for c in (exclude_categories or [])}
    pathway_level = next((lv for lv in levels if lv["target"] == "pathway"), None)
    if not excluded:
        log.info("KEGG category filter disabled (exclude_kegg_categories is empty).")
    elif pathway_level and pathway_level["col"] in df.columns:
        categories = fetch_kegg_pathway_categories_cached(
            Path(cache_dir) / "kegg_pathway_categories.json" if cache_dir else None
        )
        if not categories:
            log.warning("KEGG category filter skipped: the KEGG pathway hierarchy (br08901) is unavailable.")
        else:
            known = {c.casefold() for c in categories.values()}
            unknown = sorted(c for c in exclude_categories if str(c).strip().casefold() not in known)
            if unknown:
                log.warning(f"exclude_kegg_categories not in KEGG BRITE br08901: {unknown}. "
                            f"Known categories: {sorted(set(categories.values()))}")

            def _excluded(term: str) -> bool:
                m = _KEGG_PATHWAY_ID_RE.match(term.strip())
                cat = categories.get(f"map{m.group(1)}") if m else None
                return cat is not None and cat.casefold() in excluded

            df, removed, n = drop_terms(df, pathway_level["col"], pathway_level["name_col"], _excluded)
            log.info(f"KEGG category filter ({sorted(exclude_categories)}): removed {len(removed)} "
                     f"pathway terms ({n} feature assignments).")
    return df


def filter_by_genome_support(df: pd.DataFrame, support: Dict[str, set], levels) -> pd.DataFrame:
    """
    Keep a term of each level (KEGG pathway/module/reaction, ModelSEED reaction, MetaCyc pathway,
    SEED subsystem) only if at least one tx/px gene of the full annotation tables reaches it
    (``support``: {level column: term IDs}, from ``kegg_genome_support`` and
    ``modelseed_genome_support``). Removes, e.g., maps reached only through metabolites, such as
    bacterial antibiotic biosynthesis in an alga.
    """
    for level in levels:
        col = level["col"]
        if col not in df.columns:
            continue
        supported = support.get(col, set())
        df, removed, n = drop_terms(df, col, level["name_col"], lambda t, s=supported: t not in s)
        log.info(f"Genome-support filter: {col}: removed {len(removed)} terms without a tx/px gene "
                 f"({n} feature assignments); {len(supported)} terms supported by the genome.")
    return df


# -----------------------------------------------------------------------------
# Gene Ontology: go-basic.obo download/parse and true-path propagation
# -----------------------------------------------------------------------------

GO_BASIC_OBO_URL = "http://purl.obolibrary.org/obo/go/go-basic.obo"
GO_ROOT_TERMS = frozenset({"GO:0008150", "GO:0003674", "GO:0005575"})  # BP, MF, CC namespace roots
_GO_ID_RE = re.compile(r"^GO:\d{7}$")


def fetch_go_basic_obo(cache_dir: Union[str, Path], timeout: int = 120) -> Optional[Path]:
    """Path to ``go-basic.obo`` in ``cache_dir``, downloading it once. None if unavailable."""
    path = Path(cache_dir) / "go-basic.obo"
    if path.is_file() and path.stat().st_size > 0:
        log.info(f"Loading GO ontology from local cache: {path}")
        return path
    try:
        resp = requests.get(GO_BASIC_OBO_URL, timeout=timeout, headers={"User-Agent": "go-basic-download/1.0"})
        resp.raise_for_status()
    except requests.RequestException as exc:
        log.warning(f"Failed to download {GO_BASIC_OBO_URL}: {exc}")
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".obo.part")
    tmp.write_bytes(resp.content)
    tmp.replace(path)
    log.info(f"Saved GO ontology to {path}")
    return path


def parse_go_obo(path: Union[str, Path]) -> Dict[str, dict]:
    """
    Minimal OBO parser for GO ``[Term]`` stanzas.

    Returns ``{'names': {id: name}, 'parents': {id: {is_a and part_of parents}},
    'primary': {alt_id or obsolete id: current id}, 'obsolete': {ids}}``; obsolete
    terms with a single ``replaced_by`` map to their replacement, the others are
    listed in ``obsolete``.
    """
    names: Dict[str, str] = {}
    parents: Dict[str, set] = {}
    primary: Dict[str, str] = {}
    obsolete: set = set()
    term: Optional[dict] = None

    def _flush(t: Optional[dict]) -> None:
        if not t or "id" not in t:
            return
        tid = t["id"]
        names[tid] = t.get("name", "")
        parents[tid] = set(t.get("parents", ()))
        for alt in t.get("alt", ()):
            primary[alt] = tid
        if t.get("obsolete"):
            if len(t.get("replaced_by", ())) == 1:
                primary[tid] = t["replaced_by"][0]
            else:
                obsolete.add(tid)

    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith("["):
                _flush(term)
                term = {} if line == "[Term]" else None
                continue
            if term is None or ":" not in line:
                continue
            tag, value = (x.strip() for x in line.split(":", 1))
            if tag == "id":
                term["id"] = value
            elif tag == "name":
                term["name"] = value
            elif tag == "alt_id":
                term.setdefault("alt", []).append(value)
            elif tag == "is_a":
                term.setdefault("parents", []).append(value.split()[0])
            elif tag == "relationship":
                parts = value.split()
                if len(parts) >= 2 and parts[0] == "part_of":
                    term.setdefault("parents", []).append(parts[1])
            elif tag == "is_obsolete":
                term["obsolete"] = value == "true"
            elif tag == "replaced_by":
                term.setdefault("replaced_by", []).append(value.split()[0])
    _flush(term)
    return {"names": names, "parents": parents, "primary": primary, "obsolete": obsolete}


def go_ancestors(term: str, parents: Dict[str, set], memo: Optional[Dict[str, frozenset]] = None) -> frozenset:
    """Every ancestor of ``term`` over is_a and part_of (the term itself excluded)."""
    if memo is not None and term in memo:
        return memo[term]
    seen: set = set()
    stack = [term]
    while stack:
        for parent in parents.get(stack.pop(), ()):
            if parent not in seen:
                seen.add(parent)
                stack.append(parent)
    result = frozenset(seen)
    if memo is not None:
        memo[term] = result
    return result


def propagate_go_annotations(
    df: pd.DataFrame,
    go_cols: List[Tuple[str, Optional[str]]],
    ontology: Dict[str, dict],
    sep: str = ";;",
) -> pd.DataFrame:
    """
    True-path rule: add every is_a / part_of ancestor to each feature's GO terms.

    ``go_cols`` are ``(id_col, name_col)`` pairs (``annotation_types.go_term_columns``).
    ID cells may be ';;'- or ','-separated; alternative and replaced (obsolete) IDs are
    mapped to the current ID and obsolete IDs without a replacement are dropped (they
    are no longer part of the ontology). The three namespace roots (GO:0008150,
    GO:0003674, GO:0005575) are never kept. IDs are rewritten sorted and ';;'-joined, with names
    from the ontology in the aligned name column (``<id_col>_name`` when the type has
    no name column).
    """
    df = df.copy()
    names, parents, primary = ontology["names"], ontology["parents"], ontology["primary"]
    obsolete = ontology.get("obsolete", set())
    memo: Dict[str, frozenset] = {}
    for id_col, name_col in go_cols:
        out_name_col = name_col or f"{id_col}_name"
        name_cells = df[name_col] if name_col else pd.Series(None, index=df.index, dtype=object)
        new_ids, new_names = [], []
        n_before = n_after = n_features = 0
        for ids_cell, names_cell in zip(df[id_col], name_cells):
            tokens = [t.strip() for t in re.split(r";;|,", ids_cell)] if isinstance(ids_cell, str) else []
            terms = [t for t in tokens if _GO_ID_RE.match(t)]
            if not terms:
                new_ids.append(ids_cell)
                new_names.append(names_cell)
                continue
            given = names_cell.split(sep) if isinstance(names_cell, str) else []
            original = dict(zip(terms, (n.strip() for n in given))) if len(given) == len(terms) else {}
            expanded: set = set()
            for t in terms:
                current = primary.get(t, t)
                if current in obsolete:
                    continue
                expanded.add(current)
                expanded |= go_ancestors(current, parents, memo)
            expanded -= GO_ROOT_TERMS
            n_features += 1
            n_before += len(set(terms))
            n_after += len(expanded)
            if not expanded:
                new_ids.append(None)
                new_names.append(None)
                continue
            ordered = sorted(expanded)
            new_ids.append(sep.join(ordered))
            new_names.append(sep.join((names.get(t) or original.get(t, "")).replace(sep, ",") for t in ordered))
        df[id_col] = new_ids
        df[out_name_col] = new_names
        if n_features:
            log.info(f"GO propagation ({id_col}): {n_features} features; mean GO terms per feature "
                     f"{n_before / n_features:.1f} -> {n_after / n_features:.1f} (is_a + part_of ancestors, "
                     "namespace roots excluded).")
    return df


# ===============================
# Helper scripts for annotation caching
# ===============================

def load_json_cache(cache_path: Optional[Union[str, Path]]) -> Dict:
    """Load a JSON cache file if it exists, else return an empty dict."""
    if cache_path is None:
        return {}
    cache_path = Path(cache_path)
    if cache_path.exists():
        try:
            with open(cache_path, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            log.warning(f"Failed to load cache {cache_path}: {exc}")
            return {}
    return {}


def save_json_cache(cache_path: Optional[Union[str, Path]], data: Dict) -> None:
    """Write a dict to a JSON cache file, creating parent dirs as needed."""
    if cache_path is None:
        return
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(data, f, indent=2)


def get_cached_lookup(
    keys: List[str],
    cache_path: Optional[Union[str, Path]],
    fetch_fn: Callable[[List[str]], Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Generic disk-cached key -> value lookup.

    Loads an existing JSON cache, determines which `keys` are missing,
    calls `fetch_fn(missing_keys)` to fetch only those, merges the result
    into the cache, writes it back to disk, and returns the subset of the
    (now up-to-date) cache relevant to `keys`.
    """
    cache = load_json_cache(cache_path)
    missing = [k for k in keys if k not in cache]

    if missing:
        log.info(f"KEGG cache: fetching {len(missing)} new entries "
                  f"({len(keys) - len(missing)} already cached) -> {cache_path}")
        new_data = fetch_fn(missing)
        cache.update(new_data)
        save_json_cache(cache_path, cache)
    else:
        log.info(f"KEGG cache: all {len(keys)} entries found in cache, no API calls needed ({cache_path})")

    return {k: cache.get(k) for k in keys}


# ====================================
# Data linking and integration functions
# ====================================

def load_link_table(link_table_path: Union[str, Path]) -> pd.DataFrame:
    """Read the link_table.csv file and return it as a DataFrame.

    The link table must contain a ``unique_group`` column (the shared sample
    name used as column names in linked/processed data) plus one column per
    dataset, polarity, and (when multiple MX combinations are configured)
    chromatography.
    All remaining columns are treated as sample-level metadata categories.

    Args:
        link_table_path: Path to the link_table.csv file.

    Returns:
        pd.DataFrame: The link table with stripped column names.
    """
    path = Path(link_table_path)
    if not path.is_file():
        raise FileNotFoundError(f"Link table not found: {path}")

    link_table = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig", dtype=str)
    link_table.columns = link_table.columns.astype(str).str.strip()

    if "unique_group" not in link_table.columns:
        raise ValueError(
            "link_table.csv must contain a 'unique_group' column with shared sample names."
        )

    link_table["unique_group"] = link_table["unique_group"].astype(str).str.strip()
    if (link_table["unique_group"] == "").any() or link_table["unique_group"].eq("nan").any():
        raise ValueError("link_table.csv contains a blank 'unique_group' value.")

    log.info(f"Loaded link table from {path} with {len(link_table)} rows and columns: {list(link_table.columns)}")
    return link_table


def link_data_across_datasets(
    datasets: list,
    integrated_metadata: "pd.DataFrame",
    overlap_only: bool = True,
) -> dict:
    """Rename raw_data columns for each dataset using the link table, then
    optionally restrict to samples present in all datasets.

    For each dataset the appropriate link-table column is selected:
    * ``{dataset_name}`` — plain column (e.g. ``tx``, ``px``)
    * ``{dataset_name}_neg`` / ``{dataset_name}_pos`` — polarity columns
    * ``{dataset_name}_{chromatography}_neg`` /
      ``{dataset_name}_{chromatography}_pos`` — multi-combination MX columns

    The column values are the *original* column names in ``ds.raw_data``; they
    are renamed to the corresponding ``unique_group`` values.

    Args:
        datasets: List of Dataset objects with a ``raw_data`` attribute and a
            ``dataset_name`` / optional ``polarity`` attribute.
        integrated_metadata: The full link table DataFrame (as returned by
            ``load_link_table``).
        overlap_only: If True, restrict each dataset's linked data to samples
            present in all datasets.

    Returns:
        dict mapping dataset_name → linked pd.DataFrame (features × samples,
        columns are ``unique_group`` values).
    """
    unified_data: dict = {}
    sample_sets: dict = {}

    for ds in datasets:
        name = ds.dataset_name
        log.info(f"Linking {name} data using link table...")

        raw = ds.raw_data
        feature_id_col = raw.columns[0]

        chromatographies = getattr(ds, "chromatography", [])
        configured_polarities = getattr(ds, "polarity", [])
        if (
            isinstance(chromatographies, list)
            and isinstance(configured_polarities, list)
            and (len(chromatographies) > 1 or len(configured_polarities) > 1)
        ):
            polarities = [
                (polarity, polarity.lower())
                for polarity in configured_polarities
            ]

            feature_ids = raw[feature_id_col].astype(str)
            linked_parts = []
            used_link_columns = []
            for chrom in chromatographies:
                for _, polarity_suffix in polarities:
                    suffix = f"_{chrom.lower()}_{polarity_suffix}"
                    feature_mask = feature_ids.str.endswith(suffix)
                    if not feature_mask.any():
                        continue

                    sample_col = f"{name}_{chrom.lower()}_{polarity_suffix}"
                    if sample_col not in integrated_metadata.columns:
                        log.warning(
                            "Skipping MX chromatography/polarity %s because "
                            "link_table.csv has no '%s' column.",
                            suffix[1:], sample_col,
                        )
                        continue

                    lt = integrated_metadata[[sample_col, "unique_group"]].copy()
                    lt[sample_col] = lt[sample_col].replace(r"^\s*$", pd.NA, regex=True)
                    lt = lt.dropna(subset=[sample_col])
                    lt[sample_col] = (
                        lt[sample_col].astype(str)
                        .str.replace(r"\.mzML$", "", regex=True)
                        .str.strip()
                    )
                    if lt[sample_col].duplicated().any():
                        dups = lt.loc[
                            lt[sample_col].duplicated(keep=False), sample_col
                        ].unique().tolist()
                        raise ValueError(
                            f"link_table.csv has duplicate raw sample names in "
                            f"column '{sample_col}': {dups}"
                        )
                    mapping = dict(zip(lt[sample_col], lt["unique_group"]))
                    sample_cols_to_keep = [
                        col for col in raw.columns[1:] if col in mapping
                    ]
                    if not sample_cols_to_keep:
                        log.warning(
                            "Skipping MX chromatography/polarity %s because no "
                            "raw sample columns match link_table column '%s'.",
                            suffix[1:], sample_col,
                        )
                        continue

                    data_subset = raw.loc[
                        feature_mask, [feature_id_col] + sample_cols_to_keep
                    ].copy()
                    data_subset = data_subset.set_index(feature_id_col)
                    data_subset = data_subset.rename(columns=mapping)
                    if data_subset.columns.duplicated().any():
                        data_subset = data_subset.T.groupby(data_subset.columns).sum().T
                    linked_parts.append(data_subset)
                    used_link_columns.append(sample_col)

            if not linked_parts:
                raise ValueError(
                    "No MX chromatography/polarity features could be linked. Check "
                    "that configured peak files and corresponding "
                    "mx_<chromatography>_<polarity> link-table columns exist."
                )
            data_subset = pd.concat(linked_parts, axis=0, sort=False)
            log.info(
                "Dataset '%s': linked using chromatography/polarity columns %s.",
                name, used_link_columns,
            )
        else:
            # Use a plain dataset column when present; otherwise combine its polarity columns.
            if name in integrated_metadata.columns:
                sample_cols = [name]
            else:
                polarity_cols = [
                    col for col in integrated_metadata.columns
                    if col.startswith(f"{name}_")
                    and col[len(name) + 1:] in ("pos", "neg")
                ]
                if polarity_cols:
                    sample_cols = polarity_cols
                    log.info(
                        "Dataset '%s': using polarity columns %s from link table.",
                        name, sample_cols,
                    )
                else:
                    raise ValueError(
                        f"link_table.csv has no column for dataset '{name}' "
                        f"(expected '{name}', '{name}_pos', or '{name}_neg'). "
                        f"Available columns: {list(integrated_metadata.columns)}"
                    )

            mapping: dict = {}
            for sample_col in sample_cols:
                lt = integrated_metadata[[sample_col, "unique_group"]].copy()
                lt[sample_col] = lt[sample_col].replace(r"^\s*$", pd.NA, regex=True)
                lt = lt.dropna(subset=[sample_col])
                lt[sample_col] = (
                    lt[sample_col].astype(str)
                    .str.replace(r"\.mzML$", "", regex=True)
                    .str.strip()
                )
                if lt[sample_col].duplicated().any():
                    dups = lt.loc[
                        lt[sample_col].duplicated(keep=False), sample_col
                    ].unique().tolist()
                    raise ValueError(
                        f"link_table.csv has duplicate raw sample names in "
                        f"column '{sample_col}': {dups}"
                    )
                mapping.update(dict(zip(lt[sample_col], lt["unique_group"])))

            sample_cols_to_keep = [
                col for col in raw.columns[1:] if col in mapping
            ]
            if not sample_cols_to_keep:
                raise ValueError(
                    f"No raw_data columns for '{name}' matched any link-table entry. "
                    f"raw_data sample columns: {raw.columns[1:].tolist()[:10]}..."
                )

            data_subset = raw[[feature_id_col] + sample_cols_to_keep].copy()
            data_subset = data_subset.set_index(feature_id_col)
            data_subset = data_subset.rename(columns=mapping)
            if data_subset.columns.duplicated().any():
                data_subset = data_subset.T.groupby(data_subset.columns).sum().T

        unified_data[name] = data_subset
        sample_sets[name] = set(data_subset.columns)
        log.info("Dataset '%s': linked %d samples.", name, len(data_subset.columns))

    # Restrict to overlapping samples if requested.
    if overlap_only and len(unified_data) > 1:
        log.info("Restricting to samples present in all datasets...")
        overlapping = set.intersection(*sample_sets.values())
        if not overlapping:
            raise ValueError("No overlapping samples found across datasets.")
        for name in unified_data:
            unified_data[name] = unified_data[name][
                [col for col in unified_data[name].columns if col in overlapping]
            ]

    # Save and return (DataFrames are already indexed by feature ID).
    for ds in datasets:
        df = unified_data[ds.dataset_name]
        write_integration_file(df, ds.output_dir, ds._linked_data_filename, indexing=True)
        unified_data[ds.dataset_name] = df

    return unified_data

def integrate_data(
    datasets: list,
    overlap_only: bool = True,
    output_filename: str = "integrated_data",
    output_dir: str = None,
    data_attr: str = "scaled_data",
) -> pd.DataFrame:
    """
    Concatenate per-dataset feature matrices into a single integrated matrix.

    Used by both tracks after per-dataset scaling is complete:

    * **sample_resolution** — concatenates ``ds.scaled_data`` (features x samples)
      across datasets.  Columns are sample IDs; overlapping samples are enforced
      when ``overlap_only=True``.
    * **condition_resolution** — concatenates ``ds.scaled_data`` (features x contrasts)
      across datasets.  Columns are contrast names (``A_vs_B``); shared contrasts
      are enforced when ``overlap_only=True``.

    In both cases the function is purely a concatenation step — all transformation
    logic lives in ``scale_all_datasets()`` / ``scale_data_lfc()``.

    Parameters
    ----------
    datasets : list
        Dataset objects.  Each must have a non-empty ``data_attr`` attribute.
    overlap_only : bool
        If True, restrict columns to those present in every dataset.
    output_filename : str
        Output CSV filename (without extension).
    output_dir : str
        Directory to write the output file.
    data_attr : str
        Per-dataset attribute to read.  Always ``"scaled_data"`` — both tracks
        write their output to ``ds.scaled_data``.

    Returns
    -------
    pd.DataFrame
        Integrated features x columns matrix.
    """
    log.info(f"Concatenating per-dataset matrices (data_attr='{data_attr}')...")

    dataset_data: Dict[str, pd.DataFrame] = {}
    sample_sets: Dict[str, set] = {}

    for ds in datasets:
        source_df = getattr(ds, data_attr, None)
        if source_df is None or source_df.empty:
            raise ValueError(
                f"Dataset '{ds.dataset_name}' missing attribute '{data_attr}'. "
                "Run scale_all_datasets() before integrate_data() in sample_resolution track."
            )
        data_copy = source_df.copy()
        if not data_copy.index.astype(str).str.startswith(f"{ds.dataset_name}_").all():
            data_copy.index = [f"{ds.dataset_name}_{idx}" for idx in data_copy.index]
        dataset_data[ds.dataset_name] = data_copy
        sample_sets[ds.dataset_name] = set(data_copy.columns.astype(str))
        log.info(f"\t{ds.dataset_name}: {data_copy.shape[0]} features")

    if overlap_only and len(dataset_data) > 1:
        log.info("\tRestricting to overlapping columns across all datasets...")
        overlapping_cols = set.intersection(*sample_sets.values())
        if not overlapping_cols:
            raise ValueError(
                f"No overlapping columns found across datasets for attr='{data_attr}'."
            )
        shared_cols = sorted(list(overlapping_cols))
        for ds_name, data in dataset_data.items():
            data.columns = data.columns.astype(str)
            dataset_data[ds_name] = data[shared_cols]
        log.info(f"\t{len(shared_cols)} overlapping columns retained.")

    integrated_data = pd.concat(dataset_data.values(), axis=0)
    integrated_data.index.name = "features"
    integrated_data = integrated_data.fillna(0)

    log.info(
        f"Integrated dataset: {integrated_data.shape[0]} features x "
        f"{integrated_data.shape[1]} columns"
    )

    if output_dir:
        log.info("Writing integrated data table...")
        write_integration_file(integrated_data, output_dir, output_filename, indexing=True)

    return integrated_data


# ====================================
# Plotting functions
# ====================================

def _draw_pca(ax, pca_df: pd.DataFrame, hue_col: str,
              title: str, alpha: float = 0.75) -> None:
    """Add KDE + scatter to *ax* for the supplied PCA DataFrame."""
    sns.kdeplot(
        data=pca_df,
        x="PCA1",
        y="PCA2",
        hue=hue_col,
        fill=True,
        alpha=alpha,
        palette="viridis",
        bw_adjust=2,
        ax=ax,
        warn_singular=False
    )
    sns.scatterplot(
        data=pca_df,
        x="PCA1",
        y="PCA2",
        hue=hue_col,
        palette="viridis",
        alpha=alpha,
        s=50,
        edgecolor="w",
        linewidth=0.5,
        ax=ax,
    )
    ax.set_xlabel("PCA1")
    ax.set_ylabel("PCA2")
    ax.set_title(title, fontsize=10)
    ax.legend(title=hue_col, loc="best", fontsize=8)

def plot_simple_pca(
    df: pd.DataFrame,
    metadata: pd.DataFrame,
    metadata_variables: List[str] = ["group"],
    title: str = "PCA Plot",
    output_dir: str = None,):
    """
    Plot a simple PCA for a single dataset and metadata variable.
    """
    df_samples = set(df.columns)
    if 'unique_group' not in metadata.columns:
        metadata['unique_group'] = metadata.index
    meta_samples = set(metadata["unique_group"])
    common = list(df_samples & meta_samples)

    # build PCA matrix
    X = (
        df.T.loc[common]
        .replace([np.inf, -np.inf], np.nan)
        .apply(pd.to_numeric, errors='coerce')
        .fillna(0)
    )

    pca = PCA(n_components=2)
    pcs = pca.fit_transform(X)
    pca_df = pd.DataFrame(pcs, columns=["PCA1", "PCA2"], index=X.index)
    pca_df = pca_df.reset_index().rename(columns={"index": "unique_group"})

    # attach metadata columns (all of them - KD-plot can use any)
    pca_df = pca_df.merge(metadata, on="unique_group", how="left")

    # individual PDF plots
    for meta_var in metadata_variables:
        fig, ax = plt.subplots(figsize=(6, 5))
        plot_title = f"{title} - {meta_var}"
        _draw_pca(ax, pca_df, hue_col=meta_var, title=title, alpha=0.75)
        display(fig)
    
        if output_dir:
            # Save the plot if output_dir is specified
            filename = f"{plot_title.replace(' ', '_').replace('-', '_')}.pdf"
            log.info(f"Saving plot to {output_dir}/{filename}...")
            fig.savefig(f"{output_dir}/{filename}")
        
        plt.close(fig)

    # Print sample locations on PCA as table of X,Y coordinates
    coord_df = pca_df[['unique_group', 'PCA1', 'PCA2']]
    print("PCA Sample Coordinates:")
    display(coord_df)

def plot_simple_histogram(
    dataframe: pd.DataFrame,
    plot_title: str,
    output_dir: str = None,
    bins: int = 50,
    transparency: float = 0.8,
    xlog: bool = False,
    ylog: bool = True,
) -> None:

    plt.figure(figsize=(6, 4))
    palette = sns.color_palette("viridis", 1)

    sns.histplot(
        dataframe.values.flatten(),
        bins=bins,
        kde=False,
        color=palette[0],
        element="step",
        edgecolor="black",
        fill=True,
        alpha=transparency
    )

    plt.xlabel('Abundance')
    if xlog:
        plt.xscale('log')
        plt.xlabel('Abundance (log)')

    plt.ylabel('Frequency')
    if ylog:
        plt.yscale('log')
        plt.ylabel('Frequency (log)')

    plt.title(plot_title)

    if output_dir:
        # Save the plot if output_dir is specified
        filename = f"{plot_title.replace(' ', '_')}.pdf"
        log.info(f"Saving plot to {output_dir}/{filename}...")
        plt.savefig(f"{output_dir}/{filename}")

    plt.show()
    plt.close()


def plot_data_variance_histogram(
    dataframes: dict[str, pd.DataFrame],
    bins: int = 50,
    transparency: float = 0.8,
    xlog: bool = False,
    ylog: bool = False,
    output_dir: str = None,
) -> None:
    """
    Plot histograms of values for multiple datasets on the same plot.

    Args:
        dataframes (dict of str: pd.DataFrame): Dictionary mapping labels to feature matrices.
        bins (int): Number of histogram bins.
        transparency (float): Alpha for bars.
        xlog (bool): Use log scale for x-axis.
        output_dir (str, optional): Output directory for plots.

    Returns:
        None
    """

    plt.figure(figsize=(6, 4))
    palette = sns.color_palette("viridis", len(dataframes))

    for i, (label, df) in enumerate(dataframes.items()):
        sns.histplot(
            df.values.flatten(),
            bins=bins,
            kde=False,
            color=palette[i],
            label=label,
            element="step",
            edgecolor="black",
            fill=True,
            alpha=transparency
        )

    plt.xlabel('Normalized Abundance')
    if xlog:
        plt.xscale('log')
        plt.xlabel('Normalized Abundance (log)')

    plt.ylabel('Frequency')
    if ylog:
        plt.yscale('log')
        plt.ylabel('Frequency (log)')

    plt.title(f'Histogram of Integrated Datasets')

    plt.legend()

    # Save the plot if output_dir is specified
    filename = f"distribution_of_integrated_datasets.pdf"
    log.info(f"Saving plot to {output_dir}/{filename}...")
    plt.savefig(f"{output_dir}/{filename}")
    
    plt.show()
    plt.close()

# ==========================================
# Annotation coverage
# ==========================================

ANNOTATION_COVERAGE_COLS = ("kegg_pathway", "kegg_module", "kegg_reaction",
                            "modelseed_reaction", "metacyc_pathway", "seed_subsystem")


def log_annotation_coverage(
    df: pd.DataFrame,
    cols=ANNOTATION_COVERAGE_COLS,
    missing_token: str = "Unassigned",
    title: str = "Annotation coverage",
) -> pd.DataFrame:
    """
    Log, for each data type (feature-ID prefix: tx, mx, px, ...), how many and
    what fraction of features have at least one term in each annotation column.

    ``df`` is indexed by feature ID or has a ``feature_id`` column. Returns
    the coverage table (rows = columns checked, cells = "n (pct%)").
    """
    if "feature_id" in df.columns:
        df = df.set_index("feature_id")
    cols = [c for c in cols if c in df.columns]
    if not cols or df.empty:
        return pd.DataFrame()

    prefixes = df.index.to_series().astype(str).str.split("_", n=1).str[0]
    totals = prefixes.value_counts().sort_index()

    def _has_term(cell) -> bool:
        if cell is None or (not isinstance(cell, str) and pd.isna(cell)):
            return False
        return any(t.strip() and t.strip() != missing_token for t in str(cell).split(";"))

    table = pd.DataFrame(index=cols, columns=[f"{p} (n={n})" for p, n in totals.items()], dtype=object)
    for col in cols:
        annotated = df[col].map(_has_term).groupby(prefixes).sum()
        for p, n in totals.items():
            k = int(annotated.get(p, 0))
            table.loc[col, f"{p} (n={n})"] = f"{k} ({100 * k / n:.1f}%)" if n else "0 (0.0%)"

    log.info(f"{title} (features with >=1 term):")
    for line in table.to_string().splitlines():
        log.info(f"  {line}")
    return table
