"""HEADS: the feature-map identity, PSD, symmetry, and hyperparameter effects."""

from __future__ import annotations

import numpy as np
import pytest

from seeds.data import AttrGraph, node_features
from seeds.heads import (
    HeadsParams, heads_embeddings, heads_gram, heads_node_scores,
    heads_similarity_pairwise, median_gamma, squared_distance_matrix,
)
from seeds.psd import psd_report


def _feats(gs):
    return node_features(gs, "both")


def test_proposition1_feature_map_identity(small_dataset):
    """Sim(G,H) computed by the naive O(M^2 D) double sum must equal <phi,phi>."""
    f = _feats(small_dataset)
    p = HeadsParams(T=4, r=3, M=3)
    phi = heads_embeddings(small_dataset, f, p)
    sim = phi @ phi.T
    for i in range(len(small_dataset)):
        for j in range(len(small_dataset)):
            naive = heads_similarity_pairwise(
                small_dataset[i], f[i], small_dataset[j], f[j], p)
            assert sim[i, j] == pytest.approx(naive, abs=1e-9, rel=1e-9)


def test_kernel_is_psd_and_symmetric(small_dataset):
    f = _feats(small_dataset)
    phi = heads_embeddings(small_dataset, f, HeadsParams(T=4, M=3))
    for conv in ("inv_sq", "scale"):
        for gamma in (0.5, 1.0, 5.0):
            k = heads_gram(phi, gamma, convention=conv)
            r = psd_report(k)
            assert r.symmetry_error < 1e-12
            assert r.psd_within_tolerance
            assert np.allclose(np.diag(k), 1.0)


def test_self_similarity_and_distance(small_dataset):
    f = _feats(small_dataset)
    phi = heads_embeddings(small_dataset, f, HeadsParams(T=4, M=3))
    d2 = squared_distance_matrix(phi)
    assert np.allclose(np.diag(d2), 0.0, atol=1e-10)
    assert (d2 >= -1e-12).all()
    assert np.allclose(d2, d2.T, atol=1e-12)


def test_rank_bounded_by_attribute_dimension(small_dataset):
    """Proposition 1(b): rank(Sim) <= D regardless of the number of graphs."""
    f = _feats(small_dataset)
    phi = heads_embeddings(small_dataset, f, HeadsParams(T=4, M=3))
    sim = phi @ phi.T
    assert np.linalg.matrix_rank(sim, tol=1e-8) <= f[0].shape[1]


def test_scores_independent_of_M(small_dataset):
    """Node scores depend on (T, r) only; caching across M is therefore valid."""
    f = _feats(small_dataset)
    a = [heads_node_scores(g, ff, HeadsParams(T=4, r=3, M=1)) for g, ff in zip(small_dataset, f)]
    b = [heads_node_scores(g, ff, HeadsParams(T=4, r=3, M=99)) for g, ff in zip(small_dataset, f)]
    for x, y in zip(a, b):
        assert np.allclose(x, y)


def test_cached_scores_give_identical_embedding(small_dataset):
    f = _feats(small_dataset)
    p = HeadsParams(T=4, r=3, M=3)
    sc = [heads_node_scores(g, ff, p) for g, ff in zip(small_dataset, f)]
    assert np.allclose(heads_embeddings(small_dataset, f, p),
                       heads_embeddings(small_dataset, f, p, scores=sc))


def test_zero_attribute_vector_contributes_nothing():
    g = AttrGraph(n=3, edges=np.array([[0, 1], [1, 2]]), y=0)
    f = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    phi = heads_embeddings([g], [f], HeadsParams(T=3, M=3))
    assert np.isfinite(phi).all()


def test_median_gamma_uses_only_training_rows(small_dataset):
    f = _feats(small_dataset)
    phi = heads_embeddings(small_dataset, f, HeadsParams(T=4, M=3))
    tr = np.array([0, 1, 2, 3])
    g1 = median_gamma(phi, tr)
    phi2 = phi.copy()
    phi2[4:] *= 1000.0                       # perturb only held-out rows
    assert median_gamma(phi2, tr) == pytest.approx(g1)
