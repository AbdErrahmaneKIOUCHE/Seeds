"""Shared fixtures: tiny hand-built graphs with known spectra."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from seeds.data import AttrGraph  # noqa: E402


def _g(n, edges, labels=None, attrs=None, y=0):
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if e.size:
        e = np.unique(np.sort(e, axis=1), axis=0)
    else:
        e = np.zeros((0, 2), dtype=np.int64)
    return AttrGraph(n=n, edges=e, y=y,
                     node_labels=None if labels is None else np.asarray(labels, dtype=np.int64),
                     node_attrs=None if attrs is None else np.asarray(attrs, dtype=float))


@pytest.fixture
def empty_graph():
    return _g(0, [])


@pytest.fixture
def singleton():
    return _g(1, [], labels=[0])


@pytest.fixture
def path4():
    return _g(4, [(0, 1), (1, 2), (2, 3)], labels=[0, 1, 0, 1])


@pytest.fixture
def cycle4():
    return _g(4, [(0, 1), (1, 2), (2, 3), (3, 0)], labels=[0, 0, 0, 0])


@pytest.fixture
def complete4():
    return _g(4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)], labels=[1, 1, 1, 1])


@pytest.fixture
def star4():
    return _g(4, [(0, 1), (0, 2), (0, 3)], labels=[2, 0, 0, 0])


@pytest.fixture
def disconnected():
    """Two disjoint edges plus an isolated node."""
    return _g(5, [(0, 1), (2, 3)], labels=[0, 1, 0, 1, 2])


@pytest.fixture
def small_dataset():
    """Six tiny attributed graphs with two classes."""
    rng = np.random.default_rng(0)
    gs = []
    for i in range(6):
        n = 5 + i % 3
        edges = [(a, (a + 1) % n) for a in range(n)]
        if i % 2:
            edges.append((0, n // 2))
        gs.append(_g(n, edges, labels=rng.integers(0, 3, n),
                     attrs=rng.normal(size=(n, 2)), y=i % 2))
    return gs
