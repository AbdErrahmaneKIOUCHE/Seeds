"""Deterministic Weisfeiler-Lehman features, per node and per graph.

Two products are needed:

``wl_node_histograms``
    For every node, the multiset of WL colours occurring in its sampled local
    region, hashed into a fixed-width vector.  Used as the *structural* block of
    the local descriptor.  Hashing (rather than a learned vocabulary) keeps
    the map a pure function of the graph, so nothing is fitted on any split and
    there is no vocabulary-construction leakage path.

``wl_graph_histogram``
    The classic WL-subtree graph feature vector, used for the WL baselines and
    for the "structure only" ablation.

Colour refinement uses the standard rule ``c^{t+1}(v) = hash(c^t(v), sorted multiset
of c^t(u) for u in N(v))``, with colours canonicalised through a dictionary that
is built *per call over the graphs passed in*.  For the node-level hashed variant
this dictionary never leaves the function, so it cannot leak.
"""

from __future__ import annotations

import numpy as np

from .data import AttrGraph

_MASK = (1 << 61) - 1


def _hash_pair(a: int, b: int) -> int:
    """Deterministic 61-bit mixing function (no reliance on ``hash()``)."""
    x = (a * 0x9E3779B97F4A7C15 + b) & _MASK
    x ^= x >> 29
    x = (x * 0xBF58476D1CE4E5B9) & _MASK
    x ^= x >> 32
    return x


def wl_colours(
    graph: AttrGraph, depth: int, init: np.ndarray | None = None
) -> list[np.ndarray]:
    """Return the colour array at each WL iteration ``0..depth`` for one graph."""
    n = graph.n
    if init is None:
        base = graph.node_labels if graph.node_labels is not None else graph.degrees
        init = np.asarray(base, dtype=np.int64)
    colours = [np.asarray(init, dtype=np.int64).copy()]
    nbrs = graph.neighbours
    for _ in range(int(depth)):
        prev = colours[-1]
        new = np.empty(n, dtype=np.int64)
        for v in range(n):
            nb = np.sort(prev[nbrs[v]]) if nbrs[v].size else np.zeros(0, dtype=np.int64)
            h = int(prev[v]) & _MASK
            for c in nb:
                h = _hash_pair(h, int(c))
            new[v] = h
        colours.append(new)
    return colours


def wl_node_histograms(
    graph: AttrGraph, regions: list[np.ndarray], depth: int, n_bins: int
) -> np.ndarray:
    """Hashed WL-colour histogram of every sampled region.

    ``regions[v]`` are the node indices of the local region rooted at ``v``.
    Output is ``(n_nodes, n_bins * (depth + 1))``, L1-normalised per iteration
    block so that region size does not dominate the descriptor.
    """
    cols = wl_colours(graph, depth)
    n = graph.n
    out = np.zeros((n, n_bins * (depth + 1)), dtype=np.float64)
    for v in range(n):
        idx = regions[v]
        if idx.size == 0:
            continue
        for t, c in enumerate(cols):
            bins = (c[idx].astype(np.uint64) % np.uint64(n_bins)).astype(int)
            h = np.bincount(bins, minlength=n_bins).astype(float)
            s = h.sum()
            if s > 0:
                h /= s
            out[v, t * n_bins : (t + 1) * n_bins] = h
    return out


def wl_graph_histograms(
    graphs: list[AttrGraph], depth: int, fit_idx: np.ndarray | None = None
) -> np.ndarray:
    """Classic WL-subtree graph feature matrix.

    The colour vocabulary is built from ``graphs[fit_idx]`` only when ``fit_idx``
    is given (leak-free train/test usage); colours unseen at fit time are dropped
    at transform time, exactly as an unseen word is dropped by a fixed vocabulary.
    """
    all_cols = [wl_colours(g, depth) for g in graphs]
    fit = range(len(graphs)) if fit_idx is None else [int(i) for i in fit_idx]
    vocab: dict[tuple[int, int], int] = {}
    for gi in fit:
        for t, c in enumerate(all_cols[gi]):
            for val in np.unique(c):
                key = (t, int(val))
                if key not in vocab:
                    vocab[key] = len(vocab)
    out = np.zeros((len(graphs), max(len(vocab), 1)), dtype=np.float64)
    for gi, cols in enumerate(all_cols):
        for t, c in enumerate(cols):
            vals, counts = np.unique(c, return_counts=True)
            for val, cnt in zip(vals, counts):
                j = vocab.get((t, int(val)))
                if j is not None:
                    out[gi, j] += cnt
    return out
