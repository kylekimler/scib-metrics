# Proposal: scGraph metrics from the Islander paper

Status: development proposal. No metric implementation or benchmark behavior changes
are included yet.

## Objective and scope

Add scGraph evaluation of bio conservation to scib-metrics,
using existing cell embeddings supplied by the caller. The contribution covers
the main scGraph score and its two companion diagnostics.

Islander embedding generation, model training, losses, fine-tuning, and model
dependencies are out of scope. No Islander embeddings are required to use these
metrics.

## Sources

- Wang, Leskovec, and Regev, *Limitations of cell embedding metrics assessed using
  drifting islands*, published online 11 June 2025:
  https://doi.org/10.1038/s41587-025-02702-z
- Pinned reference implementation:
  https://github.com/Genentech/Islander/blob/26782db24682c696bb17b9d5854d86969e933c3c/src/scGraph.py
- Pinned centroid and distance helpers:
  https://github.com/Genentech/Islander/blob/26782db24682c696bb17b9d5854d86969e933c3c/src/Utils_Handler.py
- Standalone evaluation package: https://pypi.org/project/scgraph-eval/

The Islander paper uses scib-metrics to compute existing benchmark metrics.
That is separate from integrating its new scGraph evaluation into this library.

## Scores to implement

| Reference output | Computation in the pinned code | Role |
| --- | --- | --- |
| Corr-Weighted | Pearson correlation weighted by inverse reference distance | Main scGraph score |
| Corr-PCA | Unweighted Pearson correlation | Companion diagnostic |
| Rank-PCA | Spearman correlation | Companion diagnostic |

Each score averages correlations computed per cell type against the reference
consensus distance matrix. Correlations have a natural range of -1 to 1, with
larger values indicating better preservation.

The Islander README calls the primary score a weighted rank correlation and
uses the spelling `Corr-Weights`. The pinned implementation instead computes
weighted Pearson correlation and returns `Corr-Weighted`. It also computes
Spearman correlation for `Rank-PCA`, not a raw rank difference. Preserve and test
the reference computations; make these naming and description discrepancies
explicit in the public documentation.

## Reference construction

1. Accept normalized, log1p-transformed, unintegrated expression, batch labels,
   and cell-type labels with a shared cell order. Do not silently normalize or
   log-transform input.
2. Identify cell types with fewer than 10 cells globally and exclude them from
   centroid construction, matching the pinned code. This threshold is global,
   not per cell-type/batch pair.
3. Skip batches with fewer than 100 cells.
4. Within each retained batch, select 1,000 highly variable genes and calculate
   a 10-component PCA. These operations use the batch's expression data.
5. Compute coordinate-wise trimmed means for each retained cell type, removing
   5% at each end of each coordinate's distribution.
6. Compute Euclidean distances between the centroids, then normalize each
   column by its maximum.
7. Align cell-type labels across batches, average available entries, and
   normalize each consensus column by its maximum again.

All numeric settings should be configurable. Dimension limits, insufficient
features, empty retained batches, and missing labels need explicit validation
rather than silently changing the scientific definition.

## Embedding scoring and numerical behavior

Compute trimmed cell-type centroids from the caller's embedding across all
cells, calculate Euclidean distances, and normalize each column by its maximum.
Align the resulting matrix to the reference by cell-type identity.

For each cell type, compare available paired distances. The weighted score uses
weights proportional to the inverse reference distance, assigning zero weight
to zero reference distances. The unweighted reference computations include the
diagonal self-distance; preserve that behavior for parity and document it.

Handle absent cell-type pairs, coincident centroids, zero normalization maxima,
constant columns, and undefined correlations explicitly. Report how many cell
types contribute to a score; never turn undefined results into a perfect score.
Document any deliberate departure from the pinned implementation.

## Proposed integration

- Add focused metric code under `src/scib_metrics/metrics/` and export the
  supported public functions from `src/scib_metrics/__init__.py`.
- Separate reusable reference construction from scoring so multiple embeddings
  share the same batch-specific reference.
- Integrate the primary score through an opt-in `BioConservation` setting and
  the corresponding `Benchmarker` preparation and dispatch paths.
- Build the reference from the original unintegrated expression. The current
  pooled pre-integration PCA used by PCR comparison is not a substitute for
  scGraph's within-batch HVG/PCA reference.
- Expose the two companion diagnostics without silently counting three
  correlated outputs as three independent terms in the aggregate score.
- Keep existing benchmark defaults and aggregate weighting unchanged. Decide
  and document how the signed score participates in optional aggregation.
- Use the existing numerical stack; avoid importing the Islander training
  utilities, which bring in unrelated model dependencies.
- Preserve the Islander MIT copyright and license notice for any adapted code.

## Repository conventions

Use the surrounding scib-metrics implementation as the source of truth for
style and vocabulary. The following files were read before preparing this
proposal: `metrics/_sbee.py`, `metrics/_silhouette.py`,
`metrics/_pcr_comparison.py`, `benchmark/_core.py`, their corresponding tests,
the package exports, `docs/api.md`, `docs/references.bib`,
`docs/contributing.md`, `.editorconfig`, `pyproject.toml`, and
`.pre-commit-config.yaml`.

- Follow the existing function-based metric API, private helper naming,
  explicit type annotations, and import groups.
- Match the surrounding NumPy-style docstrings, parameter descriptions,
  citation markup, short comments, punctuation, and character usage.
- Use the repository's vocabulary: bio conservation, batch correction,
  pre-integration, integrated embedding, labels, batches, and benchmarking.
  Reuse existing parameter names such as `labels`, `batch_key`, `label_key`,
  and `embedding_obsm_keys` where they serve the same purpose.
- Follow Ruff's configured 120-character line length and formatting, including
  double-quoted Python strings and trailing commas in multiline calls.
- Use four-space indentation, UTF-8 encoding, LF line endings, no trailing
  whitespace, and a final newline as specified by `.editorconfig`.
- Extend the existing pytest, API documentation, citation, export, and
  `BioConservation` patterns instead of introducing parallel conventions.

Repository selection was checked on 11 December 2026: scib-metrics had a
main-branch commit on 8 December 2026; original scIB's latest main-branch commit
was on 27 April 2026.

## Acceptance checklist

- [ ] Implement reference construction and all three score variants.
- [ ] Add independent numerical fixtures matching the pinned reference code.
- [ ] Test a geometry-preserving example and a deliberately displaced cluster.
- [ ] Test invariance to cell ordering and consistent label renaming.
- [ ] Test dense/sparse expression parity and no mutation of caller data.
- [ ] Test partially overlapping labels across batches and all filtering rules.
- [ ] Test coincident centroids, constant distances, and insufficient valid data.
- [ ] Add opt-in Benchmarker integration and verify existing defaults.
- [ ] Verify reference caching across multiple embeddings.
- [ ] Add public API documentation, a minimal usage example, and the citation.
- [ ] Run the project's relevant pytest suite and formatting checks.
- [ ] Compare results on a documented public dataset before claiming paper parity.

Validation for this initial proposal: the paper, reference source, contribution
guide, and current benchmark integration points were inspected. No numerical
tests have been run because no executable implementation is included.
