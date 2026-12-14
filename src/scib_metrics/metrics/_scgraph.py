# Adapted from Genentech/Islander (MIT). See islander.LICENSE.
import warnings
from numbers import Integral
from typing import Literal

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, trim_mean

from scib_metrics._types import ArrayLike


def _check_scgraph_data(X: ArrayLike, labels: np.ndarray, trim_proportion: float) -> np.ndarray:
    if X.ndim != 2 or min(X.shape) == 0:
        raise ValueError("X must be a non-empty two-dimensional array.")
    values = X.data if sparse.issparse(X) else np.asarray(X)
    if not np.isfinite(values).all():
        raise ValueError("X must contain only finite values.")
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != X.shape[0]:
        raise ValueError("labels must have one value per cell.")
    if pd.isna(labels).any():
        raise ValueError("labels must not contain missing values.")
    if not 0 <= trim_proportion < 0.5:
        raise ValueError("trim_proportion must be in [0, 0.5).")
    return labels


def _scgraph_distances(X: np.ndarray, labels: np.ndarray, cell_types: pd.Index, trim_proportion: float) -> pd.DataFrame:
    centroids = np.stack([trim_mean(X[labels == label], trim_proportion, axis=0) for label in cell_types])
    distances = cdist(centroids, centroids)
    maxima = distances.max(axis=0)
    distances = np.divide(distances, maxima, out=np.full_like(distances, np.nan), where=maxima > 0)
    return pd.DataFrame(distances, index=cell_types, columns=cell_types)


def scgraph_reference(
    X: ArrayLike,
    labels: np.ndarray,
    batch: np.ndarray,
    n_top_genes: int = 1000,
    n_comps: int = 10,
    min_batch_size: int = 100,
    min_label_size: int = 10,
    trim_proportion: float = 0.05,
    random_state: int = 0,
) -> pd.DataFrame:
    """Compute the scGraph reference from pre-integration data :cite:p:`wang2025`.

    Select highly variable genes and compute PCA within each batch, then average
    normalized distances between cell type centroids across batches.

    Parameters
    ----------
    X
        Pre-integration array of shape (n_cells, n_genes). Must contain normalized,
        log1p-transformed expression. Dense and sparse arrays are supported.
    labels
        Array of shape (n_cells,) representing cell type labels.
    batch
        Array of shape (n_cells,) representing batch values.
    n_top_genes
        Number of highly variable genes selected within each batch.
    n_comps
        Number of principal components computed within each batch.
    min_batch_size
        Minimum number of cells in a batch.
    min_label_size
        Minimum number of cells per label across the whole dataset.
    trim_proportion
        Fraction removed from each end of each coordinate when computing centroids.
    random_state
        Random seed for PCA.

    Returns
    -------
    reference
        DataFrame of normalized distances, indexed by cell type labels on both axes.
        Pairs that do not occur together in a retained batch have missing values.

    Notes
    -----
    The input is not modified. Batches with fewer than two retained labels do not
    contribute distances. A constant distance column is undefined and remains NaN.
    The reference can be reused to evaluate several embeddings with :func:`scgraph`.
    Use the same `trim_proportion` for reference construction and embedding scoring.
    """
    if not sparse.issparse(X):
        X = np.asarray(X)
    labels = _check_scgraph_data(X, labels, trim_proportion)
    batch = np.asarray(batch)
    if batch.ndim != 1 or len(batch) != X.shape[0]:
        raise ValueError("batch must have one value per cell.")
    if pd.isna(batch).any():
        raise ValueError("batch must not contain missing values.")
    for name, value in {
        "n_top_genes": n_top_genes,
        "n_comps": n_comps,
        "min_batch_size": min_batch_size,
        "min_label_size": min_label_size,
    }.items():
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    values = X.data if sparse.issparse(X) else np.asarray(X)
    if np.any(values < 0):
        raise ValueError("X must contain non-negative, normalized, log1p-transformed expression.")

    counts = pd.Series(labels).value_counts()
    retained_labels = counts.index[counts >= min_label_size]
    distances = []
    for batch_value in pd.unique(batch):
        batch_mask = batch == batch_value
        if batch_mask.sum() < min_batch_size:
            continue
        batch_labels = labels[batch_mask]
        cell_types = pd.Index(pd.unique(batch_labels))
        cell_types = cell_types[cell_types.isin(retained_labels)]
        if len(cell_types) < 2:
            continue

        # Compute PCA within each batch, including cells excluded by min_label_size
        adata = AnnData(X[batch_mask].copy())
        sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, flavor="seurat")
        if n_comps >= min(adata.n_obs, adata.var["highly_variable"].sum()):
            raise ValueError(f"Batch {batch_value!r} has too few cells or highly variable genes for n_comps={n_comps}.")
        sc.pp.pca(adata, n_comps=n_comps, mask_var="highly_variable", svd_solver="arpack", random_state=random_state)
        distances.append(_scgraph_distances(adata.obsm["X_pca"], batch_labels, cell_types, trim_proportion))

    if not distances:
        raise ValueError("No batches with at least two retained labels remain after filtering.")
    combined = pd.concat(distances, axis=0, sort=False)
    reference = combined.groupby(level=0, sort=False).mean()
    reference = reference.reindex(index=reference.columns)
    maxima = reference.max(axis=0)
    reference = reference.div(maxima.where(maxima > 0), axis=1)
    if not np.any(reference.to_numpy() > 0):
        raise ValueError("scGraph reference is undefined: all retained cell type centroids coincide.")
    return reference


def scgraph(
    X: np.ndarray,
    labels: np.ndarray,
    reference: pd.DataFrame,
    method: Literal["weighted", "pearson", "spearman"] = "weighted",
    trim_proportion: float = 0.05,
    rescale: bool = False,
) -> float:
    """Compute scGraph bio conservation :cite:p:`wang2025`.

    Compare distances between cell types in an integrated embedding with a
    reference computed from pre-integration expression.

    Parameters
    ----------
    X
        Integrated embedding array of shape (n_cells, n_features).
    labels
        Array of shape (n_cells,) representing cell type labels.
    reference
        DataFrame returned by :func:`scgraph_reference`. All reference labels
        must occur in `labels`. Additional labels in the embedding are ignored.
    method
        Correlation to compute: 'weighted' (Corr-Weighted, the scGraph score),
        'pearson' (Corr-PCA), or 'spearman' (Rank-PCA).
    trim_proportion
        Fraction removed from each end of each coordinate when computing centroids.
        Should match the value used for `reference`.
    rescale
        Scale the correlation from [-1, 1] to [0, 1]. Higher values are better.

    Returns
    -------
    float
        Mean correlation across cell types. Undefined correlations are omitted
        with a warning. Raises ValueError if all correlations are undefined.

    Notes
    -----
    The weighted score uses inverse reference distances, with zero weight for
    zero distances. The unweighted scores include the diagonal, matching the
    original implementation. Missing reference distances are omitted pairwise.
    The original README describes weighted rank correlation, but its code
    computes weighted Pearson correlation. No ranks are used for 'weighted'.
    """
    if sparse.issparse(X):
        raise ValueError("X must be a dense embedding array.")
    X = np.asarray(X)
    labels = _check_scgraph_data(X, labels, trim_proportion)
    if method not in ("weighted", "pearson", "spearman"):
        raise ValueError("method must be 'weighted', 'pearson', or 'spearman'.")
    if not isinstance(reference, pd.DataFrame):
        raise ValueError("reference must be a DataFrame returned by scgraph_reference.")
    if (
        reference.empty
        or not reference.index.is_unique
        or not reference.columns.is_unique
        or pd.isna(reference.index).any()
        or pd.isna(reference.columns).any()
        or len(reference.index) != len(reference.columns)
        or not reference.index.isin(reference.columns).all()
    ):
        raise ValueError("reference must have the same unique, non-missing cell type labels on both axes.")
    cell_types = reference.columns
    if not cell_types.isin(labels).all():
        raise ValueError("All reference labels must occur in labels.")
    reference_values = reference.reindex(index=cell_types).to_numpy(dtype=float)
    if np.isinf(reference_values).any() or np.any(reference_values < 0):
        raise ValueError("reference distances must be non-negative and finite or NaN.")

    distances = _scgraph_distances(X, labels, cell_types, trim_proportion).to_numpy()
    scores = []
    for col in range(len(cell_types)):
        x, y = distances[:, col], reference_values[:, col]
        valid = np.isfinite(x) & np.isfinite(y)
        if method == "weighted":
            valid &= y > 0
        x, y = x[valid], y[valid]
        if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
            continue
        if method == "spearman":
            x, y = rankdata(x), rankdata(y)
        # Scaling the weights by their maximum avoids overflow for small distances
        weights = y.min() / y if method == "weighted" else np.ones_like(y)
        weights /= weights.sum()
        x = x - np.sum(weights * x)
        y = y - np.sum(weights * y)
        variance = np.sum(weights * x**2) * np.sum(weights * y**2)
        if variance > 0:
            scores.append(np.clip(np.sum(weights * x * y) / np.sqrt(variance), -1, 1))

    if not scores:
        raise ValueError("scGraph is undefined: no cell types have enough non-constant paired distances.")
    if len(scores) < len(cell_types):
        warnings.warn(f"scGraph uses {len(scores)} of {len(cell_types)} cell types; other correlations are undefined.")
    score = float(np.mean(scores))
    return (score + 1) / 2 if rescale else score
