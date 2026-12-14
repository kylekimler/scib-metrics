# scGraph

scGraph measures how well an embedding preserves distances between cell types {cite:p}`wang2025`.
It compares the embedding with a reference computed from expression within each batch.

## Compute the scores

`adata.X` must contain normalized, log1p-transformed expression before integration.
Build the reference once, then reuse it for each embedding:

```python
import scib_metrics

labels = adata.obs["cell_type"].to_numpy()
batch = adata.obs["batch"].to_numpy()
reference = scib_metrics.scgraph_reference(adata.X, labels, batch)

scores = {
    name: scib_metrics.scgraph(adata.obsm["X_emb"], labels, reference, method=method)
    for name, method in {
        "Corr-Weighted": "weighted",
        "Corr-PCA": "pearson",
        "Rank-PCA": "spearman",
    }.items()
}
```

The default is Corr-Weighted, the scGraph score. All three correlations range from -1 to 1,
with higher values indicating better agreement. Set `rescale=True` to map this range to [0, 1].

## Use with Benchmarker

scGraph is disabled by default. Enable it as a bio conservation metric:

```python
from scib_metrics.benchmark import Benchmarker, BioConservation

bm = Benchmarker(
    adata,
    batch_key="batch",
    label_key="cell_type",
    embedding_obsm_keys=["X_emb"],
    bio_conservation_metrics=BioConservation(scgraph=True),
)
bm.benchmark()
results = bm.get_results()
```

The benchmarking pipeline computes the reference once for all embeddings and uses
Corr-Weighted, rescaled to [0, 1], in the bio conservation score. Use `scgraph` directly
for Corr-PCA and Rank-PCA; they are not included as additional terms in the aggregate score.

To change reference parameters, pass `reference_kwargs`. Set `trim_proportion` outside
that dictionary so it applies to both the reference and the embeddings:

```python
metrics = BioConservation(
    scgraph={"reference_kwargs": {"n_comps": 20}, "trim_proportion": 0.1}
)
```

## Reference and correlations

The implementation follows the [original scGraph code](https://github.com/Genentech/Islander/blob/26782db24682c696bb17b9d5854d86969e933c3c/src/scGraph.py).
The defaults select 1,000 highly variable genes and compute 10 principal components
separately in each batch. Batches with fewer than 100 cells and labels with fewer than
10 cells across the dataset are excluded from the reference. Cells with excluded labels
still contribute to highly variable gene selection and PCA.

Cell type centroids use a coordinate-wise trimmed mean, removing 5% from each tail.
Euclidean distances between centroids are normalized by each column's maximum,
averaged across batches where the pair occurs, and normalized again. The embedding
uses the same centroid and distance calculations, pooling cells across batches.

Each score is the mean correlation across cell types. Corr-Weighted uses Pearson
correlation with inverse reference distances as weights; zero distances have zero
weight. Corr-PCA uses Pearson correlation and Rank-PCA uses Spearman correlation,
both including the diagonal. These definitions follow the reference code: despite
the original README's description, Corr-Weighted does not use ranks and Rank-PCA
does not subtract ranks.

Missing reference distances are omitted pairwise. Undefined correlations are omitted
with a warning that reports the number of cell types used. If no correlations are
defined, scoring raises `ValueError`. This can occur with collapsed embeddings or
too few distinct distances, especially for the weighted score.

scGraph depends on the supplied cell type labels and complements the existing metrics.
It does not measure variation within each cell type.
