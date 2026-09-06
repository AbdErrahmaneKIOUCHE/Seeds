"""Dataset loading, feature policy and graph bookkeeping."""

from __future__ import annotations

import numpy as np
import pytest

from seeds.data import AttrGraph, node_features


def test_adjacency_is_symmetric_unweighted_zero_diagonal(small_dataset):
    for g in small_dataset:
        a = np.asarray(g.adj.todense())
        assert np.allclose(a, a.T)
        assert set(np.unique(a)) <= {0.0, 1.0}
        assert np.allclose(np.diag(a), 0.0)
        assert a.sum() == 2 * g.m


def test_neighbours_match_adjacency(small_dataset):
    for g in small_dataset:
        a = np.asarray(g.adj.todense())
        for v in range(g.n):
            assert np.array_equal(g.neighbours[v], np.flatnonzero(a[v]))


def test_degrees(small_dataset):
    for g in small_dataset:
        assert g.degrees.sum() == 2 * g.m


def test_feature_policies_have_expected_width(small_dataset):
    lab = node_features(small_dataset, "labels")
    att = node_features(small_dataset, "attributes")
    both = node_features(small_dataset, "both")
    deg = node_features(small_dataset, "degree")
    assert lab[0].shape[1] + att[0].shape[1] == both[0].shape[1]
    assert deg[0].shape[1] == 31
    for f in lab:
        assert np.allclose(f.sum(axis=1), 1.0)     # one-hot


def test_duplicate_edges_are_collapsed():
    g = AttrGraph(n=3, edges=np.array([[0, 1], [0, 1], [1, 2]]), y=0)
    assert np.asarray(g.adj.todense()).sum() == 4   # two undirected edges


def test_graph_with_no_edges():
    g = AttrGraph(n=3, edges=np.zeros((0, 2), dtype=np.int64), y=0)
    assert g.m == 0 and g.degrees.sum() == 0
    assert np.asarray(g.adj.todense()).shape == (3, 3)


def test_tu_reader_reduces_to_a_simple_undirected_graph():
    """TU-format mirrors disagree on how undirected edges are listed.

    Most list every edge in both orientations; some list it twice in the same
    orientation.  A reader that only filters on ``u < v`` handles the first and
    silently doubles the edge multiset under the second, which inflates every
    degree and therefore every degree-derived feature.  The reader must
    canonicalise instead.
    """
    import tempfile
    from pathlib import Path

    from seeds.data import _read_tu

    # A triangle on 3 vertices, written in three different conventions plus a
    # self-loop, all of which must reduce to the same 3 edges.
    rows = [
        (1, 2), (2, 1),      # both orientations
        (2, 3), (2, 3),      # same orientation twice
        (3, 1),              # single orientation, u > v
        (1, 1),              # self-loop
    ]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        (p / "T_A.txt").write_text("".join(f"{a}, {b}\n" for a, b in rows))
        (p / "T_graph_indicator.txt").write_text("1\n1\n1\n")
        (p / "T_graph_labels.txt").write_text("0\n")
        g = _read_tu("T", p)

    assert len(g) == 1
    assert g[0].n == 3
    assert g[0].m == 3, f"expected 3 undirected edges, got {g[0].m}: {g[0].edges}"
    assert {tuple(e) for e in g[0].edges} == {(0, 1), (1, 2), (0, 2)}
