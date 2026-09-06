"""Kernel builders: symmetry, PSD where proved, and correct use of train_idx."""

from __future__ import annotations

import numpy as np
import pytest

from seeds.data import node_features
from seeds.kernels import (
    degree_histogram_features,
    features_to_kernel,
    rbf_from_sqdist,
    size_features,
    sqdist_from_features,
)
from seeds.psd import normalize_gram, psd_report


def test_feature_kernels_psd(small_dataset):
    tr = np.arange(4)
    for x in (size_features(small_dataset), degree_histogram_features(small_dataset)):
        for kind in ("rbf", "linear"):
            k, _ = features_to_kernel(x, tr, kind)
            assert psd_report(k).psd_within_tolerance


def test_rbf_and_sqdist_consistency():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(7, 3))
    d2 = sqdist_from_features(x)
    ref = np.array([[np.sum((a - b) ** 2) for b in x] for a in x])
    assert np.allclose(d2, ref, atol=1e-10)
    assert np.allclose(np.diag(rbf_from_sqdist(d2, 0.3)), 1.0)


def test_normalize_gram_unit_diagonal():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(6, 4))
    k = a @ a.T
    assert np.allclose(np.diag(normalize_gram(k)), 1.0)
