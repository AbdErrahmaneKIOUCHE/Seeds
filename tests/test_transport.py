"""Transport: Sinkhorn correctness/stability, sliced-Wasserstein embedding identity."""

from __future__ import annotations

import numpy as np
import pytest

from seeds.transport import (
    TransportDiagnostics, make_projections, prototype_features, sinkhorn_cost,
    sinkhorn_divergence, sliced_projection_quantiles, sliced_wasserstein, squared_cost,
)


def cloud(n, d=2, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)) + shift
    a = np.ones(n) / n
    return x, a


def test_squared_cost_matches_bruteforce():
    x, _ = cloud(5); z, _ = cloud(4, seed=1)
    c = squared_cost(x, z)
    ref = np.array([[np.sum((xi - zj) ** 2) for zj in z] for xi in x])
    assert np.allclose(c, ref, atol=1e-10)


def test_sinkhorn_converges_and_is_symmetric():
    x, a = cloud(8); z, b = cloud(8, seed=1)
    d = TransportDiagnostics()
    c1 = sinkhorn_cost(x, a, z, b, eps=0.1, diag=d)
    c2 = sinkhorn_cost(z, b, x, a, eps=0.1, diag=d)
    assert c1 == pytest.approx(c2, rel=1e-6)
    assert d.n_not_converged == 0
    assert np.isfinite(c1)


def test_sinkhorn_cost_approaches_emd_as_eps_decreases():
    """Small eps must not blow up (log-domain stability) and must move towards
    the unregularised optimum."""
    pot = pytest.importorskip("ot")
    x, a = cloud(6); z, b = cloud(6, seed=2)
    c = squared_cost(x, z)
    exact = float(pot.emd2(a, b, c))
    vals = [sinkhorn_cost(x, a, z, b, eps=e, n_iter=2000) for e in (0.5, 0.1, 0.01)]
    assert all(np.isfinite(v) for v in vals)
    assert abs(vals[-1] - exact) <= abs(vals[0] - exact) + 1e-9


def test_sinkhorn_divergence_is_zero_on_identical_measures():
    x, a = cloud(10)
    assert sinkhorn_divergence(x, a, x, a, eps=0.1) == pytest.approx(0.0, abs=1e-8)


def test_sinkhorn_divergence_nonnegative_and_symmetric():
    x, a = cloud(7); z, b = cloud(9, seed=5, shift=1.5)
    d1 = sinkhorn_divergence(x, a, z, b, eps=0.1)
    d2 = sinkhorn_divergence(z, b, x, a, eps=0.1)
    assert d1 >= -1e-9 and d1 == pytest.approx(d2, rel=1e-5)


def test_empty_cloud_is_handled():
    x, a = cloud(5)
    e = np.zeros((0, 2)); w = np.zeros(0)
    assert sinkhorn_cost(x, a, e, w, eps=0.1) == 0.0
    assert prototype_features(e, w, np.zeros((3, 2))).shape[0] > 0


def test_sliced_wasserstein_equals_quantile_embedding_distance():
    """SW_2^2 must equal ||Q(mu)-Q(nu)||^2 / (L*n_q) -- the identity that makes
    exp(-gamma SW^2) provably PSD."""
    x, a = cloud(12); z, b = cloud(15, seed=3, shift=0.7)
    proj = make_projections(2, 16, seed=0)
    qx = sliced_projection_quantiles(x, a, proj, 32)
    qz = sliced_projection_quantiles(z, b, proj, 32)
    lhs = sliced_wasserstein(x, a, z, b, proj, 32)
    rhs = float(((qx - qz) ** 2).sum() / (16 * 32))
    assert lhs == pytest.approx(rhs, rel=1e-12)


def test_sliced_wasserstein_metric_axioms():
    x, a = cloud(10); z, b = cloud(10, seed=4, shift=2.0)
    proj = make_projections(2, 32, seed=1)
    assert sliced_wasserstein(x, a, x, a, proj) == pytest.approx(0.0, abs=1e-12)
    assert sliced_wasserstein(x, a, z, b, proj) == pytest.approx(
        sliced_wasserstein(z, b, x, a, proj), rel=1e-12)
    assert sliced_wasserstein(x, a, z, b, proj) > 0


def test_prototype_features_are_deterministic_and_finite():
    x, a = cloud(20, d=3)
    p = np.random.default_rng(0).normal(size=(8, 3))
    f1 = prototype_features(x, a, p, eps=0.1)
    f2 = prototype_features(x, a, p, eps=0.1)
    assert np.allclose(f1, f2) and np.isfinite(f1).all()
    mass = f1[:8]
    assert mass.sum() == pytest.approx(1.0, abs=1e-8)   # soft assignment conserves mass
