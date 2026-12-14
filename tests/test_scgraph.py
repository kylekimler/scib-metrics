import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from anndata import AnnData
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist

import scib_metrics
from scib_metrics.benchmark import Benchmarker, BioConservation


def _example():
    rng = np.random.default_rng(42)
    labels = np.tile(np.repeat(["a", "b", "c", "d"], 30), 2)
    batch = np.repeat(["first", "second"], 120)
    means = rng.gamma(2, 2, size=(4, 24))
    counts = rng.poisson(means[np.tile(np.repeat(np.arange(4), 30), 2)])
    X = np.log1p(10000 * counts / counts.sum(axis=1, keepdims=True))
    centers = np.array([[0, 0], [1, 0], [0, 2], [4, 3]])
    embedding = centers[np.tile(np.repeat(np.arange(4), 30), 2)] + rng.normal(0, 0.1, (240, 2))
    return X, labels, batch, embedding


@pytest.fixture
def reference_data():
    return json.loads((Path(__file__).parent / "data" / "scgraph_reference.json").read_text())


def test_scgraph_reference_matches_original(reference_data):
    X, labels, batch, _ = _example()
    reference = scib_metrics.scgraph_reference(X, labels, batch)
    expected = reference_data["reference"]
    np.testing.assert_allclose(reference.loc[expected["labels"], expected["labels"]], expected["distances"], atol=1e-5)


@pytest.mark.parametrize(
    "method,column", [("weighted", "Corr-Weighted"), ("pearson", "Corr-PCA"), ("spearman", "Rank-PCA")]
)
def test_scgraph_matches_original(reference_data, method, column):
    X, labels, batch, embedding = _example()
    reference = scib_metrics.scgraph_reference(X, labels, batch)
    for key in ("X_emb", "X_shifted"):
        current = embedding.copy()
        if key == "X_shifted":
            current[labels == "b"] += [20, -10]
        score = scib_metrics.scgraph(current, labels, reference, method=method)
        assert score == pytest.approx(reference_data["scores"][key][column], abs=1e-5)
        assert scib_metrics.scgraph(current, labels, reference, method=method, rescale=True) == pytest.approx(
            (score + 1) / 2
        )


@pytest.mark.parametrize(
    "method,column", [("weighted", "Corr-Weighted"), ("pearson", "Corr-PCA"), ("spearman", "Rank-PCA")]
)
def test_scgraph_pbmc_matches_original(method, column):
    expected = json.loads((Path(__file__).parent / "data" / "scgraph_pbmc.json").read_text())
    adata = sc.datasets.pbmc68k_reduced()
    labels = adata.obs["bulk_labels"].to_numpy()
    reference = scib_metrics.scgraph_reference(adata.raw.X, labels, np.repeat("one", adata.n_obs))
    for key in ("X_pca", "X_shifted"):
        embedding = adata.obsm["X_pca"].copy()
        if key == "X_shifted":
            embedding[labels == "CD19+ B", 0] += 50
        score = scib_metrics.scgraph(embedding, labels, reference, method=method)
        assert score == pytest.approx(expected["scores"][key][column], abs=1e-5)


@pytest.mark.parametrize("method", ["weighted", "pearson", "spearman"])
def test_scgraph_displaced_cell_type(method):
    centers = np.array([[0, 0], [1, 0], [0, 2], [4, 3]])
    labels = np.repeat(["a", "b", "c", "d"], 20)
    embedding = np.repeat(centers, 20, axis=0).astype(float)
    distances = cdist(centers, centers)
    reference = pd.DataFrame(distances / distances.max(axis=0), index=list("abcd"), columns=list("abcd"))
    score = scib_metrics.scgraph(embedding, labels, reference, method=method)
    assert score == pytest.approx(1)
    assert scib_metrics.scgraph(3 * embedding + 7, labels, reference, method=method) == pytest.approx(score)
    embedding[labels == "b"] += [20, -10]
    assert scib_metrics.scgraph(embedding, labels, reference, method=method) < score


def test_scgraph_reference_sparse_and_no_mutation():
    X, labels, batch, _ = _example()
    original = X.copy()
    sparse_X = csr_matrix(X)
    sparse_original = sparse_X.copy()
    dense = scib_metrics.scgraph_reference(X, labels, batch)
    sparse_reference = scib_metrics.scgraph_reference(sparse_X, labels, batch)
    np.testing.assert_allclose(dense, sparse_reference, atol=1e-5)
    np.testing.assert_array_equal(X, original)
    assert (sparse_X != sparse_original).nnz == 0


def test_scgraph_cell_order_and_labels():
    X, labels, batch, embedding = _example()
    reference = scib_metrics.scgraph_reference(X, labels, batch)
    original = reference.copy(deep=True)
    score = scib_metrics.scgraph(embedding, labels, reference)
    order = np.random.default_rng(7).permutation(len(labels))
    reordered = scib_metrics.scgraph_reference(X[order], labels[order], batch[order])
    np.testing.assert_allclose(
        reordered.reindex(index=reference.index, columns=reference.columns), reference, atol=1e-5
    )
    assert scib_metrics.scgraph(embedding[order], labels[order], reference.iloc[::-1, ::-1]) == pytest.approx(score)
    names = dict(zip("abcd", ["four", "one", "three", "two"], strict=True))
    renamed_labels = np.array([names[label] for label in labels])
    renamed_reference = scib_metrics.scgraph_reference(X, renamed_labels, batch)
    assert scib_metrics.scgraph(embedding, renamed_labels, renamed_reference) == pytest.approx(score, abs=1e-5)
    pd.testing.assert_frame_equal(reference, original)


def test_scgraph_filtering():
    X, labels, batch, _ = _example()
    reference = scib_metrics.scgraph_reference(X, labels, batch)
    small_batch = scib_metrics.scgraph_reference(
        np.vstack([X, X[:5]]), np.r_[labels, labels[:5]], np.r_[batch, np.repeat("small", 5)]
    )
    pd.testing.assert_frame_equal(reference, small_batch)
    # Six cells per batch are retained because the label threshold is global
    keep = (labels != "a") | (np.arange(len(labels)) % 120 < 6)
    filtered = scib_metrics.scgraph_reference(X[keep], labels[keep], batch[keep], min_batch_size=80)
    assert "a" in filtered.columns
    keep = (labels != "a") | (np.arange(len(labels)) % 120 < 4)
    filtered = scib_metrics.scgraph_reference(X[keep], labels[keep], batch[keep], min_batch_size=80)
    assert "a" not in filtered.columns


def test_scgraph_missing_pairs():
    X, labels, batch, embedding = _example()
    keep = ~(((batch == "first") & (labels == "d")) | ((batch == "second") & (labels == "a")))
    reference = scib_metrics.scgraph_reference(X[keep], labels[keep], batch[keep], min_batch_size=80)
    assert np.isnan(reference.loc["a", "d"])
    assert np.isnan(reference.loc["d", "a"])
    assert np.isfinite(scib_metrics.scgraph(embedding[keep], labels[keep], reference))


@pytest.mark.parametrize("method", ["weighted", "pearson", "spearman"])
def test_scgraph_undefined(method):
    _, labels, _, embedding = _example()
    reference = pd.DataFrame(np.eye(4), index=list("abcd"), columns=list("abcd"))
    with pytest.raises(ValueError, match="undefined"):
        scib_metrics.scgraph(np.ones_like(embedding), labels, reference, method=method)


def test_scgraph_undefined_weighted_and_warning():
    _, labels, _, embedding = _example()
    values = np.ones((4, 4)) - np.eye(4)
    reference = pd.DataFrame(values, index=list("abcd"), columns=list("abcd"))
    with pytest.raises(ValueError, match="undefined"):
        scib_metrics.scgraph(embedding, labels, reference)
    reference.loc["b", "b"] = 0.5
    with pytest.warns(UserWarning, match="1 of 4"):
        assert np.isfinite(scib_metrics.scgraph(embedding, labels, reference))


def test_scgraph_constant_distances_roundoff():
    labels = np.repeat(np.arange(8), 20)
    embedding = np.random.default_rng(5).normal(size=(len(labels), 2))
    reference = pd.DataFrame(np.ones((8, 8)) - np.eye(8))
    with pytest.raises(ValueError, match="undefined"):
        scib_metrics.scgraph(embedding, labels, reference)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"trim_proportion": -0.1}, "trim_proportion"),
        ({"trim_proportion": 0.5}, "trim_proportion"),
        ({"n_comps": 24}, "too few"),
        ({"n_comps": 0}, "positive integer"),
        ({"n_top_genes": 1.5}, "positive integer"),
        ({"min_batch_size": 1000}, "No batches"),
        ({"min_label_size": 1000}, "No batches"),
    ],
)
def test_scgraph_reference_validation(kwargs, match):
    X, labels, batch, _ = _example()
    with pytest.raises(ValueError, match=match):
        scib_metrics.scgraph_reference(X, labels, batch, **kwargs)


def test_scgraph_data_validation():
    X, labels, batch, embedding = _example()
    reference = scib_metrics.scgraph_reference(X, labels, batch)
    with pytest.raises(ValueError, match="one value per cell"):
        scib_metrics.scgraph_reference(X, labels[:-1], batch)
    with pytest.raises(ValueError, match="one value per cell"):
        scib_metrics.scgraph_reference(X, labels, batch[:-1])
    with pytest.raises(ValueError, match="non-negative"):
        scib_metrics.scgraph_reference(-X, labels, batch)
    with pytest.raises(ValueError, match="finite"):
        scib_metrics.scgraph(embedding * np.nan, labels, reference)
    with pytest.raises(ValueError, match="missing"):
        scib_metrics.scgraph(embedding, np.full(len(labels), None), reference)
    with pytest.raises(ValueError, match="missing"):
        scib_metrics.scgraph_reference(X, labels, np.full(len(labels), None))
    with pytest.raises(ValueError, match="All reference labels"):
        scib_metrics.scgraph(embedding[labels != "a"], labels[labels != "a"], reference)
    with pytest.raises(ValueError, match="method must"):
        scib_metrics.scgraph(embedding, labels, reference, method="other")
    with pytest.raises(ValueError, match="same unique"):
        scib_metrics.scgraph(embedding, labels, reference.iloc[:-1])
    reference.iloc[0, 1] = np.inf
    with pytest.raises(ValueError, match="reference distances"):
        scib_metrics.scgraph(embedding, labels, reference)


def _benchmarker(scgraph):
    X, labels, batch, embedding = _example()
    adata = AnnData(X)
    adata.obs["labels"] = labels
    adata.obs["batch"] = batch
    adata.obsm["X_emb"] = embedding
    adata.obsm["X_other"] = embedding * 2
    adata.obsm["X_pre"] = X[:, :10]
    metrics = BioConservation(
        isolated_labels=False,
        nmi_ari_cluster_labels_leiden=False,
        nmi_ari_cluster_labels_kmeans=False,
        silhouette_label=False,
        clisi_knn=False,
        scgraph=scgraph,
    )
    bm = Benchmarker(
        adata,
        "batch",
        "labels",
        ["X_emb", "X_other"],
        bio_conservation_metrics=metrics,
        batch_correction_metrics=None,
        pre_integrated_embedding_obsm_key="X_pre",
        progress_bar=False,
    )
    bm._compute_neighbors = False
    return bm


def test_scgraph_benchmarker(monkeypatch):
    calls = []
    original = scib_metrics.scgraph_reference

    def reference(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(scib_metrics, "scgraph_reference", reference)
    options = {"trim_proportion": 0.1, "reference_kwargs": {"n_comps": 5, "n_top_genes": 20}}
    bm = _benchmarker(options)
    with pytest.warns(UserWarning, match="Neighbors Skipped"):
        bm.benchmark()
    assert calls == [{"trim_proportion": 0.1, "n_comps": 5, "n_top_genes": 20}]
    results = bm.get_results(clean_names=False)
    assert list(results.columns) == ["scgraph", "Bio conservation"]
    for key in ["X_emb", "X_other"]:
        adata = bm._emb_adatas[key]
        expected = scib_metrics.scgraph(
            adata.X, adata.obs["labels"], adata.uns["scgraph_reference"], trim_proportion=0.1, rescale=True
        )
        assert results.loc[key, "scgraph"] == pytest.approx(expected)
        assert results.loc[key, "Bio conservation"] == pytest.approx(expected)
    assert "scGraph" in bm.get_results().columns
    assert bm._emb_adatas["X_emb"].uns["scgraph_reference"] is bm._emb_adatas["X_other"].uns["scgraph_reference"]
    assert options == {"trim_proportion": 0.1, "reference_kwargs": {"n_comps": 5, "n_top_genes": 20}}


def test_scgraph_benchmarker_disabled(monkeypatch):
    def unexpected_reference(*args, **kwargs):
        pytest.fail("scGraph reference should not be computed")

    monkeypatch.setattr(scib_metrics, "scgraph_reference", unexpected_reference)
    assert BioConservation().scgraph is False
    bm = _benchmarker(False)
    with pytest.warns(UserWarning, match="Neighbors Skipped"):
        bm.benchmark()
    assert "scgraph" not in bm._results.index


@pytest.mark.parametrize("options", [{"method": "pearson"}, {"reference_kwargs": {"trim_proportion": 0.1}}])
def test_scgraph_benchmarker_options(options):
    with pytest.raises(ValueError):
        _benchmarker(options).prepare()
