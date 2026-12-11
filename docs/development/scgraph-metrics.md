# scGraph metrics

scGraph evaluates bio conservation by comparing relationships between cell types before and after integration.
The aim is to add it alongside the existing metrics in scib-metrics.
These are notes for the implementation; the metric functions and tests have not been added yet.

The metrics would use integrated embeddings from `adata.obsm`.
The Islander model and its training code are not needed.

See the [paper][], [original implementation][], and [centroid functions][].

## Metrics

The original implementation returns three scores:

- `Corr-Weighted`: Pearson correlation weighted by inverse reference distance. This is the scGraph score.
- `Corr-PCA`: Pearson correlation without weights.
- `Rank-PCA`: Spearman correlation.

Each score is calculated per cell type and then averaged.
Scores are in [-1, 1], where higher values indicate better preservation of cell type relationships.

The README calls `Corr-Weighted` a weighted rank correlation and names the output `Corr-Weights`.
It also describes `Rank-PCA` as rank differences.
The code computes weighted Pearson correlation and Spearman correlation, respectively.
We should follow the original implementation and document these differences.

## Pre-integration data

The input should contain normalized, log1p-transformed expression, batch labels, and cell type labels in the same cell order.
Normalization and log transformation should be done before calling the metric.

The original implementation:

1. Excludes cell types with fewer than 10 cells across the whole dataset.
2. Skips batches with fewer than 100 cells.
3. Selects 1000 highly variable genes within each batch and computes 10 principal components.
4. Computes a trimmed mean for each cell type, removing 5% from each end of each component.
5. Computes Euclidean distances between these means and divides each column by its maximum.
6. Aligns cell type labels across batches, averages the available distances, and divides each column by its maximum again.

The cell type threshold is applied across the whole dataset, not separately within each batch.
These settings should be configurable.
Inputs that are too small for the requested PCA or leave no batches should raise a clear error.

## Integrated embeddings

For each integrated embedding, compute the trimmed means across all cells, the distances between cell types,
and the same normalization by column.
Align cell type labels with the reference before calculating correlations.

The weighted correlation uses inverse reference distances, with zero weight for zero distances.
The unweighted correlations include the diagonal.
Missing cell type pairs are dropped separately for each correlation.

Tests should cover missing labels, identical centroids, constant distances, and undefined correlations.
Report how many cell types contribute to each score.
Any differences from the original implementation should be documented.

## Benchmarking pipeline

Add the functions to `scib_metrics.metrics` and the package exports.
Follow the existing metric functions, docstrings, comments, and tests when adding the implementation.

Add an optional setting in `BioConservation`, disabled by default.
Calculate the reference once and reuse it across `embedding_obsm_keys` in `Benchmarker`.
This needs the pre-integration expression data: the PCA used by `pcr_comparison` does not reproduce
the HVG selection and PCA within each batch.

Keep the existing default metrics and aggregate scores unchanged.
Before including scGraph in an aggregate score, decide how to handle its [-1, 1] range.
The three outputs should not count as three independent bio conservation metrics.

Use the existing dependencies and retain the MIT license notice for code adapted from Islander.

## Tests

Compare all three scores with the original implementation, including an example with a displaced cell type.
Also check cell order and label changes, dense and sparse inputs, missing cell types across batches,
filtering thresholds, and that the input data is not modified.

Test the optional `Benchmarker` setting, reuse of the reference across embeddings, and the existing defaults.
Add API documentation, a usage example, and the paper citation.
Run the relevant pytest tests and the checks in `.pre-commit-config.yaml`.
Compare results on a public dataset before reporting agreement with the paper.

[paper]: https://doi.org/10.1038/s41587-025-02702-z
[original implementation]: https://github.com/Genentech/Islander/blob/26782db24682c696bb17b9d5854d86969e933c3c/src/scGraph.py
[centroid functions]: https://github.com/Genentech/Islander/blob/26782db24682c696bb17b9d5854d86969e933c3c/src/Utils_Handler.py
