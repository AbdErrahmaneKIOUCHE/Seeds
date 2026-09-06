"""Local-region samplers.

``diversity_snowball``
    HEADS' Algorithm 2: grow ``S`` from a root by repeatedly adding the frontier
    node that maximises the gain in *average pairwise attribute distance*.

``ego``
    Exact ``k``-hop ego network (optionally truncated to ``T`` nodes by BFS order).

``hybrid``
    Greedy trade-off between attribute-diversity gain and structural novelty
    (number of edges the candidate contributes to ``S``), controlled by ``beta``.

Determinism
-----------
All ties are broken by the smallest node index, so every sampler is a pure
function of ``(graph, root, parameters)``: no RNG is consulted and results are
reproducible without seeding.  Node-permutation invariance is *not* claimed for
the greedy samplers (see :mod:`tests.test_sampling`); it is measured, not assumed.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from .data import AttrGraph

Sampler = Literal["ego", "diversity_snowball", "hybrid"]


def _pairwise_distance_sum(feats: np.ndarray, idx: list[int]) -> float:
    if len(idx) < 2:
        return 0.0
    x = feats[idx]
    d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    return float(d.sum() / 2.0)


def diversity_snowball(
    graph: AttrGraph, root: int, feats: np.ndarray, size: int
) -> np.ndarray:
    """HEADS Algorithm 2 with incremental diversity updates.

    ``D(S) = (1 / (|S|(|S|-1))) * sum_{p != q} d(L_p, L_q)`` (the paper's
    definition; the double sum counts each pair twice, which cancels in the
    ``argmax``).  We maintain ``sum_pairs`` incrementally, so adding a candidate
    costs ``O(|S| d)`` instead of ``O(|S|^2 d)``.

    Returns the node indices of the induced subgraph, root first.
    """
    n = graph.n
    size = int(min(size, n))
    selected = [int(root)]
    if size <= 1:
        return np.array(selected, dtype=np.int64)

    in_s = np.zeros(n, dtype=bool)
    in_s[root] = True
    nbrs = graph.neighbours
    frontier: set[int] = set(int(u) for u in nbrs[root])
    sum_pairs = 0.0  # sum over unordered pairs of d(p, q)

    while len(selected) < size and frontier:
        cand = np.fromiter(sorted(frontier), dtype=np.int64)
        # distance from each candidate to every already-selected node
        dist = np.linalg.norm(
            feats[cand][:, None, :] - feats[selected][None, :, :], axis=-1
        ).sum(axis=1)
        k = len(selected)
        # D(S u {v}) = (sum_pairs + dist_v) / (C(k+1, 2));  D(S) = sum_pairs / C(k, 2)
        denom_new = (k + 1) * k / 2.0
        denom_old = k * (k - 1) / 2.0
        d_new = (sum_pairs + dist) / denom_new
        d_old = 0.0 if denom_old == 0 else sum_pairs / denom_old
        gain = d_new - d_old
        best = int(np.argmax(gain))  # np.argmax -> first maximum -> smallest index
        v = int(cand[best])
        sum_pairs += float(dist[best])
        selected.append(v)
        in_s[v] = True
        frontier.discard(v)
        for u in nbrs[v]:
            if not in_s[u]:
                frontier.add(int(u))
    return np.array(selected, dtype=np.int64)


def ego_network(graph: AttrGraph, root: int, hops: int, max_size: int | None = None) -> np.ndarray:
    """Exact ``hops``-hop ego network, BFS order, optionally truncated."""
    seen = {int(root)}
    order = [int(root)]
    frontier = [int(root)]
    nbrs = graph.neighbours
    for _ in range(int(hops)):
        nxt: list[int] = []
        for v in frontier:
            for u in nbrs[v]:
                u = int(u)
                if u not in seen:
                    seen.add(u)
                    order.append(u)
                    nxt.append(u)
        frontier = nxt
        if not frontier:
            break
    if max_size is not None:
        order = order[: int(max_size)]
    return np.array(order, dtype=np.int64)


def hybrid_sample(
    graph: AttrGraph, root: int, feats: np.ndarray, size: int, beta: float = 0.5
) -> np.ndarray:
    """Greedy sampler maximising ``beta * normalised_diversity_gain +
    (1 - beta) * normalised_structural_novelty``.

    Structural novelty of a candidate ``v`` is the number of edges between ``v``
    and the current set ``S`` (high = fills in local structure, low = explores).
    We use ``1 / (1 + edges_to_S)`` so that the criterion prefers *expanding* the
    region rather than densifying it, which complements the diversity term.
    """
    n = graph.n
    size = int(min(size, n))
    selected = [int(root)]
    if size <= 1:
        return np.array(selected, dtype=np.int64)
    in_s = np.zeros(n, dtype=bool)
    in_s[root] = True
    nbrs = graph.neighbours
    frontier: set[int] = set(int(u) for u in nbrs[root])
    sum_pairs = 0.0

    while len(selected) < size and frontier:
        cand = np.fromiter(sorted(frontier), dtype=np.int64)
        dist = np.linalg.norm(
            feats[cand][:, None, :] - feats[selected][None, :, :], axis=-1
        ).sum(axis=1)
        k = len(selected)
        gain = (sum_pairs + dist) / ((k + 1) * k / 2.0)
        if k > 1:
            gain = gain - sum_pairs / (k * (k - 1) / 2.0)
        sel_mask = in_s  # nodes currently in S
        links = np.array([float(sel_mask[nbrs[int(v)]].sum()) if nbrs[int(v)].size else 0.0
                          for v in cand])
        novelty = 1.0 / (1.0 + links)
        g = gain / (np.abs(gain).max() + 1e-12)
        nv = novelty / (novelty.max() + 1e-12)
        score = beta * g + (1.0 - beta) * nv
        best = int(np.argmax(score))
        v = int(cand[best])
        sum_pairs += float(dist[best])
        selected.append(v)
        in_s[v] = True
        frontier.discard(v)
        for u in nbrs[v]:
            if not in_s[u]:
                frontier.add(int(u))
    return np.array(selected, dtype=np.int64)


def sample_region(
    graph: AttrGraph,
    root: int,
    feats: np.ndarray,
    sampler: Sampler,
    size: int,
    hops: int = 2,
    beta: float = 0.5,
) -> np.ndarray:
    """Dispatch to the requested sampler."""
    if sampler == "ego":
        return ego_network(graph, root, hops, max_size=size)
    if sampler == "diversity_snowball":
        return diversity_snowball(graph, root, feats, size)
    if sampler == "hybrid":
        return hybrid_sample(graph, root, feats, size, beta)
    raise ValueError(f"unknown sampler {sampler!r}")
