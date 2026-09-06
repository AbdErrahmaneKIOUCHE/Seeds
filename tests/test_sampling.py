"""Samplers: determinism, size, connectivity, permutation behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from seeds.data import AttrGraph
from seeds.sampling import diversity_snowball, ego_network, hybrid_sample, sample_region


def feats(g, dim=2, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(g.n, dim))


def test_determinism_without_seed(small_dataset):
    """No RNG is consulted: repeated calls must be bit-identical."""
    for g in small_dataset:
        f = feats(g)
        for v in range(g.n):
            a = diversity_snowball(g, v, f, 4)
            b = diversity_snowball(g, v, f, 4)
            assert np.array_equal(a, b)
            assert np.array_equal(hybrid_sample(g, v, f, 4), hybrid_sample(g, v, f, 4))


def test_size_and_root(small_dataset):
    for g in small_dataset:
        f = feats(g)
        for v in range(g.n):
            for sampler in ("diversity_snowball", "hybrid", "ego"):
                idx = sample_region(g, v, f, sampler, size=4, hops=2)
                assert idx.size <= 4
                assert v in set(idx.tolist())
                assert len(set(idx.tolist())) == idx.size  # no duplicates


def test_region_is_connected(small_dataset):
    """Snowball growth can only add frontier nodes, so regions stay connected."""
    import scipy.sparse.csgraph as csg

    for g in small_dataset:
        f = feats(g)
        for v in range(g.n):
            idx = diversity_snowball(g, v, f, 5)
            sub = g.adj[idx][:, idx]
            n_comp, _ = csg.connected_components(sub, directed=False)
            assert n_comp == 1


def test_isolated_node(disconnected):
    f = np.zeros((disconnected.n, 2))
    idx = diversity_snowball(disconnected, 4, f, 5)   # node 4 is isolated
    assert idx.tolist() == [4]


def test_size_larger_than_graph(path4):
    f = feats(path4)
    idx = diversity_snowball(path4, 0, f, 100)
    assert idx.size == path4.n


def test_exact_ego_is_permutation_invariant(small_dataset):
    """Untruncated k-hop ego networks are a function of the isomorphism class."""
    rng = np.random.default_rng(2)
    for g in small_dataset:
        f = feats(g)
        for _ in range(3):
            p = rng.permutation(g.n)
            inv = np.argsort(p)
            e2 = np.sort(np.stack([inv[g.edges[:, 0]], inv[g.edges[:, 1]]], 1), axis=1)
            g2 = AttrGraph(n=g.n, edges=e2, y=g.y)
            for v in range(g.n):
                a = set(map(int, ego_network(g, v, 2)))
                b = {int(p[u]) for u in ego_network(g2, int(inv[v]), 2)}
                assert a == b


def test_greedy_samplers_are_not_claimed_invariant(cycle4):
    """Regression guard for a *documented limitation*: with tied attributes the
    greedy sampler's output depends on the node labelling.  If this ever becomes
    invariant the audit text must be updated."""
    f = np.ones((cycle4.n, 2))          # fully tied attributes
    a = diversity_snowball(cycle4, 0, f, 3)
    assert a.tolist() == sorted(a.tolist())  # deterministic, index-ordered growth
