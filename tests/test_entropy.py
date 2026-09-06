"""Entropy conventions: edge cases, exactness, truncation, permutation invariance."""

from __future__ import annotations

import numpy as np
import pytest

from seeds.entropy import (
    combinatorial_laplacian, degree_shannon_entropy, entropies_from_spectra,
    heads_entropy, label_shannon_entropy, local_structure_features,
    moments_from_spectrum, normalized_laplacian, renyi_entropy, spectral_moments,
    structure_from_adjacency, von_neumann_entropy,
)


def dense(g):
    return np.asarray(g.adj.todense(), dtype=float)


def test_empty_and_singleton(empty_graph, singleton):
    for g in (empty_graph, singleton):
        a = dense(g)
        assert von_neumann_entropy(a) == 0.0
        assert heads_entropy(a) == 0.0
        assert renyi_entropy(a) == 0.0
        assert np.isfinite(degree_shannon_entropy(a))


def test_von_neumann_bounds(path4, cycle4, complete4, star4):
    """0 <= H(rho) <= log n for a genuine density matrix."""
    for g in (path4, cycle4, complete4, star4):
        a = dense(g)
        h = von_neumann_entropy(a)
        assert -1e-12 <= h <= np.log(g.n) + 1e-9


def test_complete_graph_is_maximally_mixed(complete4):
    """K_n: L has eigenvalues {0, n,...,n}, so rho has n-1 equal eigenvalues
    1/(n-1) and H = log(n-1)."""
    a = dense(complete4)
    assert von_neumann_entropy(a) == pytest.approx(np.log(3), abs=1e-9)


def test_disconnected_and_isolated_nodes(disconnected):
    a = dense(disconnected)
    h = von_neumann_entropy(a)
    assert np.isfinite(h) and h > 0
    ev = np.linalg.eigvalsh(normalized_laplacian(a))
    assert ev.min() >= -1e-9 and ev.max() <= 2 + 1e-9


def test_heads_entropy_is_negative_on_dense_regions(complete4, cycle4):
    """Documented defect of the published formula, not of this implementation:
    without trace normalisation the top eigenvalues of L_sym exceed 1, so
    -sigma log sigma < 0."""
    for g in (complete4, cycle4):
        assert heads_entropy(dense(g), r=3) < 0


def test_truncation_never_exceeds_exact(path4, cycle4, complete4, star4, disconnected):
    for g in (path4, cycle4, complete4, star4, disconnected):
        a = dense(g)
        assert von_neumann_entropy(a, r=2) <= von_neumann_entropy(a) + 1e-12


def test_permutation_invariance_of_all_entropies(path4, star4, disconnected):
    rng = np.random.default_rng(1)
    for g in (path4, star4, disconnected):
        a = dense(g)
        for _ in range(5):
            p = rng.permutation(g.n)
            b = a[np.ix_(p, p)]
            assert von_neumann_entropy(a) == pytest.approx(von_neumann_entropy(b), abs=1e-10)
            assert heads_entropy(a) == pytest.approx(heads_entropy(b), abs=1e-10)
            assert renyi_entropy(a) == pytest.approx(renyi_entropy(b), abs=1e-10)
            assert degree_shannon_entropy(a) == pytest.approx(degree_shannon_entropy(b))
            assert np.allclose(spectral_moments(a), spectral_moments(b), atol=1e-10)
            assert np.allclose(local_structure_features(a), local_structure_features(b), atol=1e-9)


def test_renyi_alpha_one_matches_von_neumann(path4, star4):
    for g in (path4, star4):
        a = dense(g)
        assert renyi_entropy(a, alpha=1.0) == pytest.approx(von_neumann_entropy(a), abs=1e-9)


def test_fast_path_matches_reference(path4, cycle4, complete4, star4, disconnected):
    """entropies_from_spectra / moments_from_spectrum / structure_from_adjacency
    must equal the standalone implementations they replace."""
    kinds = ("von_neumann", "von_neumann_trunc", "heads", "renyi2")
    for g in (path4, cycle4, complete4, star4, disconnected):
        a = dense(g)
        ev_sym = np.linalg.eigvalsh(normalized_laplacian(a))
        ev_comb = np.linalg.eigvalsh(combinatorial_laplacian(a))
        fast = entropies_from_spectra(ev_sym, ev_comb, kinds, r=3, norm=1.0)
        ref = [von_neumann_entropy(a), von_neumann_entropy(a, r=3),
               heads_entropy(a, r=3), renyi_entropy(a, 2.0)]
        assert np.allclose(fast, ref, atol=1e-10)
        assert np.allclose(moments_from_spectrum(ev_sym, 3), spectral_moments(a, 3), atol=1e-12)
        assert np.allclose(structure_from_adjacency(a, a.sum(1)),
                           local_structure_features(a), atol=1e-12)


def test_zero_log_zero_convention():
    """A graph with an isolated node has a zero eigenvalue; the entropy must stay
    finite (0 log 0 = 0)."""
    a = np.zeros((3, 3))
    a[0, 1] = a[1, 0] = 1.0
    assert np.isfinite(von_neumann_entropy(a))
    assert von_neumann_entropy(a) == pytest.approx(0.0, abs=1e-12)


def test_label_entropy():
    assert label_shannon_entropy(np.array([])) == 0.0
    assert label_shannon_entropy(np.array([1, 1, 1])) == pytest.approx(0.0)
    assert label_shannon_entropy(np.array([0, 1])) == pytest.approx(np.log(2))
