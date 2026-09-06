"""Leakage guards.

The contract every kernel builder must satisfy: *nothing* fitted inside the
builder may depend on rows outside ``train_idx``.  We test this by perturbing the
held-out rows and asserting that the training block of the resulting Gram matrix
is unchanged.  This catches scalers, prototypes, bandwidths and vocabularies that
accidentally see the test set.
"""

from __future__ import annotations

import numpy as np
import pytest

from seeds.cache import cached
from seeds.data import node_features
from seeds.heads import HeadsParams, heads_embeddings, median_gamma
from seeds.kernels import (
    features_to_kernel,
    heads_kernel,
    median_heuristic_gamma,
    size_features,
    sqdist_from_features,
)
from seeds.wl_features import wl_graph_histograms


TRAIN = np.arange(4)
TEST = np.arange(4, 6)




def test_heads_bandwidth_uses_training_rows_only(small_dataset):
    f = node_features(small_dataset, "both")
    phi = heads_embeddings(small_dataset, f, HeadsParams(T=4, M=3))
    g1 = median_gamma(phi, TRAIN)
    phi[TEST] *= 100.0
    assert median_gamma(phi, TRAIN) == pytest.approx(g1)


def test_median_heuristic_ignores_test_block():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, 3))
    d2 = sqdist_from_features(x)
    g1 = median_heuristic_gamma(d2, TRAIN)
    d2[np.ix_(TEST, TEST)] += 1000.0
    assert median_heuristic_gamma(d2, TRAIN) == pytest.approx(g1)


def test_feature_standardisation_ignores_test_rows(small_dataset):
    x = size_features(small_dataset)
    k1, _ = features_to_kernel(x, TRAIN, "rbf")
    x2 = x.copy()
    x2[TEST] *= 100.0
    k2, _ = features_to_kernel(x2, TRAIN, "rbf")
    assert np.allclose(k1[np.ix_(TRAIN, TRAIN)], k2[np.ix_(TRAIN, TRAIN)], atol=1e-9)


def test_wl_vocabulary_can_be_restricted_to_training_graphs(small_dataset):
    """With fit_idx given, colours that occur only in held-out graphs must not
    create feature columns."""
    full = wl_graph_histograms(small_dataset, depth=2)
    fitted = wl_graph_histograms(small_dataset, depth=2, fit_idx=TRAIN)
    assert fitted.shape[1] <= full.shape[1]
    assert (fitted[TRAIN].sum(axis=0) > 0).all()




def test_labels_are_never_passed_to_a_kernel_builder():
    """Static guard: a kernel builder takes training *indices*, never targets.

    Nothing stops a future edit from threading `y` into a builder "just for the
    bandwidth". This asserts the signatures stay label-free, which is the cheap
    structural version of the leakage argument the protocol section makes.
    """
    import inspect

    from seeds.kernels import features_to_kernel, heads_kernel, seeds_kernel

    for fn in (seeds_kernel, heads_kernel, features_to_kernel):
        params = set(inspect.signature(fn).parameters)
        assert not ({"y", "labels", "targets", "y_train", "test_idx"} & params), fn.__name__


def test_seeds_blocks_do_not_depend_on_the_split(small_dataset):
    """The descriptor is a function of (graphs, features, config) and nothing else.

    If it depended on the split, caching it across folds -- which the driver does
    -- would leak test-fold information into training. Building it twice under
    different notional splits must give identical bytes.
    """
    from seeds.data import node_features
    from seeds.seeds import SeedsConfig, build_seeds

    f = node_features(small_dataset, "both")
    cfg = SeedsConfig()
    a = build_seeds(small_dataset, f, cfg)
    b = build_seeds(small_dataset, f, cfg)
    assert set(a) == set(b)
    for k in a:
        assert np.array_equal(a[k], b[k]), k


def test_seeds_cache_roundtrip_is_value_identical(small_dataset, tmp_path, monkeypatch):
    """A cache hit must return exactly what a recomputation would have returned."""
    import seeds.cache as cache_mod
    from seeds.data import node_features
    from seeds.seeds import SeedsConfig, build_seeds

    monkeypatch.setattr(cache_mod, "CACHE_DIR", tmp_path)
    f = node_features(small_dataset, "both")
    cfg = SeedsConfig()
    key = {"unit": "test", **cfg.key()}
    a = cached("unit", key, lambda: build_seeds(small_dataset, f, cfg))
    b = cached("unit", key,
               lambda: (_ for _ in ()).throw(AssertionError("cache missed")))
    assert set(a) == set(b)
    for k in a:
        assert np.array_equal(a[k], b[k]), k
