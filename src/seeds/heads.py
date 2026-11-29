"""Faithful reimplementation of HEADS (Kiouche, Seba & Ourdjini, PRL 2025).

The published method is:

1. for every node ``v`` of ``G``, grow an induced subgraph ``G_{S_v}`` of size ``T``
   by attribute-diversity snowball sampling (Algorithm 2);
2. score ``v`` by ``S(G_{S_v}) = -sum_{k<=r} sigma_k log sigma_k`` over the ``r``
   largest eigenvalues of the normalised Laplacian of ``G_{S_v}``;
3. keep the top-``M`` nodes ``V_r(G)`` by that score;
4. ``Sim(G,H) = sum_{i in V_r(G)} sum_{j in V_r(H)} cos(a_i, a_j) S(G_{S_i}) S(G_{S_j})``;
5. ``K(G,H) = exp( -(Sim(G,G) - 2 Sim(G,H) + Sim(H,H)) / gamma^2 )``.

Structural observation used throughout this repository
------------------------------------------------------
Writing ``ahat_i = a_i / ||a_i||`` and

    phi(G) = sum_{i in V_r(G)} S(G_{S_i}) * ahat_i   in  R^D,

step 4 is exactly ``Sim(G,H) = <phi(G), phi(H)>`` because
``cos(a_i,a_j) = <ahat_i, ahat_j>`` and the double sum factorises.  Consequently
step 5 is ``K(G,H) = exp(-||phi(G) - phi(H)||^2 / gamma^2)``: a Gaussian RBF
kernel on an explicit ``D``-dimensional embedding (Proposition 1; see also the
standalone HEADS repository, https://github.com/AbdErrahmaneKIOUCHE/HEADS) and
:func:`heads_embeddings`.  Both the naive ``O(M^2)`` pairwise
form (:func:`heads_similarity_pairwise`) and the ``O(D)`` embedding form are
implemented; ``tests/test_heads.py`` asserts they agree to machine precision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import AttrGraph
from .entropy import dense_sub_adjacency, heads_entropy, von_neumann_entropy
from .sampling import diversity_snowball, sample_region

_EPS = 1e-12


@dataclass(frozen=True)
class HeadsParams:
    """Hyperparameters of HEADS.  Defaults are the paper's Table 2 values."""

    T: int = 10           # sampled subgraph size
    r: int = 3            # retained eigenvalues
    M: int = 10           # representative nodes per graph
    gamma: float | str = 0.01   # RBF bandwidth, or "median" heuristic
    sampler: str = "diversity_snowball"
    entropy: str = "heads"      # "heads" (paper) | "vn_exact" | "vn_trunc"
    normalize_attrs: bool = True
    normalize_kernel: bool = False   # K/sqrt(K_ii K_jj); off = paper behaviour
    gamma_convention: str = "inv_sq"  # "inv_sq": exp(-d^2/gamma^2)  (as printed in
                                      # the paper);  "scale": exp(-gamma * d^2)
                                      # (the scikit-learn convention). Both are
                                      # evaluated because the paper's gamma = 0.01
                                      # is degenerate under the printed convention.


def _entropy_of(sub_adj: np.ndarray, p: HeadsParams) -> float:
    if p.entropy == "heads":
        return heads_entropy(sub_adj, r=p.r)
    if p.entropy == "vn_exact":
        return von_neumann_entropy(sub_adj, r=None, matrix="comb")
    if p.entropy == "vn_trunc":
        return von_neumann_entropy(sub_adj, r=p.r, matrix="comb")
    raise ValueError(f"unknown entropy convention {p.entropy!r}")


def heads_node_scores(graph: AttrGraph, feats: np.ndarray, p: HeadsParams) -> np.ndarray:
    """Entropy score of every node's sampled subgraph.

    Depends only on ``(T, r, sampler, entropy)``, **not** on ``M`` or ``gamma``,
    so it is computed once and reused across the ``M``/``gamma`` grid.
    """
    n = graph.n
    if n == 0:
        return np.zeros(0)
    adj = graph.adj
    scores = np.empty(n, dtype=np.float64)
    for v in range(n):
        nodes = (
            diversity_snowball(graph, v, feats, p.T)
            if p.sampler == "diversity_snowball"
            else sample_region(graph, v, feats, p.sampler, p.T)
        )
        scores[v] = _entropy_of(dense_sub_adjacency(adj, nodes), p)
    return scores


def heads_graph_descriptor(
    graph: AttrGraph, feats: np.ndarray, p: HeadsParams,
    scores: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(representative_indices, entropy_scores)`` for one graph.

    ``representative_indices`` are the top-``M`` nodes by entropy score; ties are
    broken deterministically by node index.
    """
    if scores is None:
        scores = heads_node_scores(graph, feats, p)
    if scores.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    m = int(min(p.M, scores.size))
    # descending score, ties -> smaller node index (stable sort on negated score)
    order = np.argsort(-scores, kind="stable")[:m]
    return np.sort(order), scores[np.sort(order)]


def heads_embeddings(
    graphs: list[AttrGraph], feats: list[np.ndarray], p: HeadsParams,
    scores: list[np.ndarray] | None = None,
    constant_weights: bool = False,
) -> np.ndarray:
    """Explicit HEADS embedding ``phi(G) in R^D`` for every graph, stacked ``(n, D)``.

    Nodes whose attribute vector is exactly zero contribute nothing (their cosine
    similarity is undefined; we define ``ahat = 0``, which is the only choice that
    keeps ``Sim`` bilinear).

    ``constant_weights`` replaces every entropy score by the dataset-wide mean
    score, giving the "does the entropy weighting matter at all?" control used in
    the ablation study.
    """
    dim = feats[0].shape[1]
    out = np.zeros((len(graphs), dim), dtype=np.float64)
    if constant_weights:
        allsc = np.concatenate([s for s in (scores or [])]) if scores else None
        const = float(allsc.mean()) if allsc is not None and allsc.size else 1.0
    for gi, (g, f) in enumerate(zip(graphs, feats)):
        idx, sc = heads_graph_descriptor(g, f, p, None if scores is None else scores[gi])
        if idx.size == 0:
            continue
        a = f[idx]
        if p.normalize_attrs:
            nrm = np.linalg.norm(a, axis=1, keepdims=True)
            a = np.divide(a, nrm, out=np.zeros_like(a), where=nrm > _EPS)
        out[gi] = (np.full(idx.size, const) if constant_weights else sc) @ a
    return out


def heads_similarity_pairwise(
    g1: AttrGraph, f1: np.ndarray, g2: AttrGraph, f2: np.ndarray, p: HeadsParams,
    scores1: np.ndarray | None = None, scores2: np.ndarray | None = None,
) -> float:
    """Naive ``O(M^2 D)`` evaluation of ``Sim(G1, G2)`` -- the published form.

    ``scores1`` / ``scores2`` let the per-graph descriptor stage be computed once
    and shared, so that a timing comparison against the embedding form measures
    the *Gram stage* alone instead of re-running the descriptors ``n^2`` times.
    """
    i1, s1 = heads_graph_descriptor(g1, f1, p, scores1)
    i2, s2 = heads_graph_descriptor(g2, f2, p, scores2)
    if i1.size == 0 or i2.size == 0:
        return 0.0
    a1, a2 = f1[i1], f2[i2]
    n1 = np.linalg.norm(a1, axis=1, keepdims=True)
    n2 = np.linalg.norm(a2, axis=1, keepdims=True)
    a1 = np.divide(a1, n1, out=np.zeros_like(a1), where=n1 > _EPS)
    a2 = np.divide(a2, n2, out=np.zeros_like(a2), where=n2 > _EPS)
    cos = a1 @ a2.T
    return float((cos * np.outer(s1, s2)).sum())


def squared_distance_matrix(phi: np.ndarray) -> np.ndarray:
    """``||phi_i - phi_j||^2`` = ``Sim_ii - 2 Sim_ij + Sim_jj``, clipped at 0."""
    sq = (phi * phi).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (phi @ phi.T)
    np.maximum(d2, 0.0, out=d2)
    np.fill_diagonal(d2, 0.0)
    return 0.5 * (d2 + d2.T)


def heads_gram(
    phi: np.ndarray, gamma: float, normalize: bool = False, convention: str = "inv_sq"
) -> np.ndarray:
    """``K = exp(-D2 / gamma^2)`` (``inv_sq``, as printed in the paper) or
    ``K = exp(-gamma * D2)`` (``scale``, the scikit-learn convention).

    Both are exposed because the published value ``gamma = 0.01`` is degenerate
    under the printed convention (``1/gamma^2 = 10^4`` drives ``K`` to the identity
    for the observed embedding norms), while it is well scaled under the other.
    """
    d2 = squared_distance_matrix(phi)
    k = np.exp(-d2 / (gamma**2)) if convention == "inv_sq" else np.exp(-gamma * d2)
    if normalize:
        d = np.sqrt(np.clip(np.diag(k), _EPS, None))
        k = k / np.outer(d, d)
    return 0.5 * (k + k.T)


def median_gamma(phi: np.ndarray, train_idx: np.ndarray | None = None) -> float:
    """Median heuristic: ``gamma = sqrt(median ||phi_i - phi_j||^2)`` over the
    *training* rows only, so no test information leaks into the bandwidth."""
    sub = phi if train_idx is None else phi[train_idx]
    d2 = squared_distance_matrix(sub)
    iu = np.triu_indices(sub.shape[0], 1)
    med = float(np.median(d2[iu])) if iu[0].size else 1.0
    return float(np.sqrt(max(med, _EPS)))
