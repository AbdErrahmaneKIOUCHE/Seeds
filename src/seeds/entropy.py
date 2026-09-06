"""Spectral entropy descriptors for (sub)graphs.

Two conventions are implemented and kept strictly separate, because the HEADS
paper conflates them:

``heads`` (paper-faithful)
    ``S(G) = -sum_{k<=r} sigma_k log sigma_k`` where ``sigma_k`` are the ``r``
    *largest* eigenvalues of the symmetric normalised Laplacian
    ``L_sym = I - D^{-1/2} A D^{-1/2}`` **without** trace normalisation.  Since
    ``spec(L_sym) subset [0, 2]``, terms with ``sigma_k > 1`` contribute a
    *negative* amount, so this quantity is not an entropy and can be negative.

``density`` (physically correct von Neumann entropy)
    ``rho = L / tr(L)`` with ``L = D - A`` the combinatorial Laplacian, so
    ``rho >= 0`` and ``tr(rho) = 1``; ``H(G) = -sum_k lambda_k log lambda_k`` with
    the convention ``0 log 0 = 0``.  ``H`` is then a genuine von Neumann entropy
    in ``[0, log n]``.  The same construction applies to ``L_sym / tr(L_sym)``.

Both exact and top-``r``-truncated variants are provided so that the truncation
error can be measured rather than assumed negligible.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import scipy.sparse as sp

EntropyConvention = Literal["heads", "density_comb", "density_sym"]

_EPS = 1e-12


def normalized_laplacian(adj: np.ndarray) -> np.ndarray:
    """Symmetric normalised Laplacian ``I - D^-1/2 A D^-1/2``.

    Isolated nodes get a zero row/column *and* a unit diagonal, matching the
    standard convention ``L_sym[i, i] = 1`` iff ``deg(i) > 0`` and ``0`` otherwise.
    """
    deg = adj.sum(axis=1)
    with np.errstate(divide="ignore"):
        dinv = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, _EPS)), 0.0)
    lap = -(dinv[:, None] * adj * dinv[None, :])
    idx = np.arange(adj.shape[0])
    lap[idx, idx] = np.where(deg > 0, 1.0, 0.0)
    return 0.5 * (lap + lap.T)


def combinatorial_laplacian(adj: np.ndarray) -> np.ndarray:
    """``L = D - A``."""
    lap = -np.asarray(adj, dtype=np.float64).copy()
    idx = np.arange(adj.shape[0])
    lap[idx, idx] = adj.sum(axis=1)
    return 0.5 * (lap + lap.T)


def _plogp(x: np.ndarray) -> np.ndarray:
    """``-x log x`` with the convention ``0 log 0 = 0``; negative ``x`` clipped."""
    out = np.zeros_like(x)
    mask = x > _EPS
    out[mask] = -x[mask] * np.log(x[mask])
    return out


def spectrum(adj: np.ndarray, matrix: str = "sym") -> np.ndarray:
    """Eigenvalues (ascending) of the chosen Laplacian; empty graph -> ``[]``."""
    n = adj.shape[0]
    if n == 0:
        return np.zeros(0)
    lap = normalized_laplacian(adj) if matrix == "sym" else combinatorial_laplacian(adj)
    return np.linalg.eigvalsh(lap)


def heads_entropy(adj: np.ndarray, r: int | None = 3) -> float:
    """HEADS' entropy surrogate: ``-sum`` over the ``r`` **largest** eigenvalues
    of the *un-normalised* ``L_sym`` of ``sigma log sigma``.

    Faithful to Eq. (S(G_Si)) of the paper.  Returned value may be negative --
    that is a property of the published formula, not a bug here.
    """
    ev = spectrum(adj, "sym")
    if ev.size == 0:
        return 0.0
    top = ev if r is None or r >= ev.size else ev[-int(r):]
    top = np.clip(top, 0.0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(top > _EPS, -top * np.log(top), 0.0)
    return float(terms.sum())


def von_neumann_entropy(
    adj: np.ndarray, r: int | None = None, matrix: str = "comb"
) -> float:
    """True von Neumann entropy of ``rho = L / tr(L)`` (``0 log 0 = 0``).

    With ``r`` given, only the ``r`` largest eigenvalues of ``rho`` are summed --
    the truncation whose error we measure in ``scripts/run_ablations.py``.
    """
    ev = spectrum(adj, "sym" if matrix == "sym" else "comb")
    if ev.size == 0:
        return 0.0
    tr = ev.sum()
    if tr <= _EPS:
        return 0.0
    lam = np.clip(ev / tr, 0.0, None)
    if r is not None and r < lam.size:
        lam = lam[-int(r):]
    return float(_plogp(lam).sum())


def renyi_entropy(adj: np.ndarray, alpha: float = 2.0, matrix: str = "comb") -> float:
    """Renyi-``alpha`` entropy of ``rho = L / tr(L)``; ``alpha -> 1`` falls back to
    von Neumann."""
    if abs(alpha - 1.0) < 1e-9:
        return von_neumann_entropy(adj, matrix=matrix)
    ev = spectrum(adj, "sym" if matrix == "sym" else "comb")
    if ev.size == 0:
        return 0.0
    tr = ev.sum()
    if tr <= _EPS:
        return 0.0
    lam = np.clip(ev / tr, 0.0, None)
    s = float(np.power(lam[lam > _EPS], alpha).sum())
    if s <= _EPS:
        return 0.0
    return float(np.log(s) / (1.0 - alpha))


def degree_shannon_entropy(adj: np.ndarray) -> float:
    """Shannon entropy of the degree distribution of the (sub)graph."""
    n = adj.shape[0]
    if n == 0:
        return 0.0
    deg = adj.sum(axis=1).astype(int)
    counts = np.bincount(deg)
    p = counts[counts > 0] / n
    return float(_plogp(p).sum())


def label_shannon_entropy(labels: np.ndarray) -> float:
    """Shannon entropy of the node-label distribution."""
    if labels.size == 0:
        return 0.0
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(_plogp(p).sum())


def spectral_moments(adj: np.ndarray, k: int = 3, normalise: bool = True) -> np.ndarray:
    """First ``k`` moments ``(1/n) sum_i lambda_i^p`` of ``L_sym``, ``p = 1..k``.

    Cheap, permutation-invariant structural summaries that complement entropy.
    """
    ev = spectrum(adj, "sym")
    if ev.size == 0:
        return np.zeros(k)
    m = np.array([np.mean(ev**p) for p in range(1, k + 1)])
    if normalise:
        m = m / np.maximum(1.0, np.abs(m).max())
    return m


def local_structure_features(adj: np.ndarray) -> np.ndarray:
    """``[n, density, mean_degree, clustering, assortativity_or_0]``.

    All quantities are permutation invariant and defined for empty / singleton /
    disconnected subgraphs (undefined statistics fall back to ``0``).
    """
    n = adj.shape[0]
    if n == 0:
        return np.zeros(5)
    deg = adj.sum(axis=1)
    m = deg.sum() / 2.0
    density = 0.0 if n < 2 else 2.0 * m / (n * (n - 1))
    # global clustering coefficient = 3 * triangles / triples
    a = np.asarray(adj, dtype=np.float64)
    tri = np.trace(a @ a @ a) / 6.0
    triples = float(np.sum(deg * (deg - 1)) / 2.0)
    clustering = 0.0 if triples <= _EPS else 3.0 * tri / triples
    # degree assortativity (Pearson correlation of end-point degrees)
    iu = np.triu_indices(n, 1)
    mask = a[iu] > 0
    if mask.sum() >= 2:
        du, dv = deg[iu[0]][mask], deg[iu[1]][mask]
        x = np.concatenate([du, dv])
        y = np.concatenate([dv, du])
        sx, sy = x.std(), y.std()
        assort = 0.0 if sx < _EPS or sy < _EPS else float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))
    else:
        assort = 0.0
    return np.array([n, density, deg.mean() if n else 0.0, clustering, assort], dtype=float)


def dense_sub_adjacency(adj_csr: sp.csr_matrix, nodes: np.ndarray) -> np.ndarray:
    """Dense adjacency of the subgraph induced on ``nodes`` (order preserved)."""
    if nodes.size == 0:
        return np.zeros((0, 0))
    sub = adj_csr[nodes][:, nodes]
    return np.asarray(sub.todense(), dtype=np.float64)


# --------------------------------------------------------------------------- #
# spectrum-reuse fast path
# --------------------------------------------------------------------------- #
def entropies_from_spectra(
    ev_sym: np.ndarray, ev_comb: np.ndarray, kinds: tuple[str, ...],
    r: int = 3, norm: float = 1.0,
) -> list[float]:
    """Evaluate several entropy descriptors from already-computed spectra.

    Computing ``eigvalsh`` once per region instead of once per descriptor is the
    single largest constant-factor saving in the descriptor stage; the values are
    identical to the per-descriptor functions (asserted in ``tests/test_entropy.py``).
    """
    out: list[float] = []
    tr = ev_comb.sum()
    lam = np.clip(ev_comb / tr, 0.0, None) if tr > _EPS else np.zeros_like(ev_comb)
    for kind in kinds:
        if kind == "von_neumann":
            out.append(float(_plogp(lam).sum()) / norm)
        elif kind == "von_neumann_trunc":
            out.append(float(_plogp(lam[-r:] if r < lam.size else lam).sum()) / norm)
        elif kind == "heads":
            top = np.clip(ev_sym[-r:] if r < ev_sym.size else ev_sym, 0.0, None)
            with np.errstate(divide="ignore", invalid="ignore"):
                out.append(float(np.where(top > _EPS, -top * np.log(top), 0.0).sum()))
        elif kind == "renyi2":
            s2 = float(np.power(lam[lam > _EPS], 2.0).sum())
            out.append((float(-np.log(s2)) if s2 > _EPS else 0.0) / norm)
        elif kind == "degree_shannon":
            out.append(float("nan"))  # filled by the caller (needs the adjacency)
        elif kind == "label_shannon":
            out.append(float("nan"))  # filled by the caller (needs labels)
        else:
            raise ValueError(f"unknown entropy descriptor {kind!r}")
    return out


def moments_from_spectrum(ev: np.ndarray, k: int = 3, normalise: bool = True) -> np.ndarray:
    """Spectral moments from a precomputed ``L_sym`` spectrum."""
    if ev.size == 0:
        return np.zeros(k)
    m = np.array([np.mean(ev ** p) for p in range(1, k + 1)])
    if normalise:
        m = m / max(1.0, float(np.abs(m).max()))
    return m


def structure_from_adjacency(a: np.ndarray, deg: np.ndarray) -> np.ndarray:
    """``[n, density, mean_degree, clustering, assortativity]`` from a dense block."""
    n = a.shape[0]
    if n == 0:
        return np.zeros(5)
    m = deg.sum() / 2.0
    density = 0.0 if n < 2 else 2.0 * m / (n * (n - 1))
    a2 = a @ a
    tri = float((a2 * a).sum()) / 6.0
    triples = float(np.sum(deg * (deg - 1)) / 2.0)
    clustering = 0.0 if triples <= _EPS else 3.0 * tri / triples
    iu = np.triu_indices(n, 1)
    mask = a[iu] > 0
    if mask.sum() >= 2:
        du, dv = deg[iu[0]][mask], deg[iu[1]][mask]
        x = np.concatenate([du, dv]); yv = np.concatenate([dv, du])
        sx, sy = x.std(), yv.std()
        assort = 0.0 if sx < _EPS or sy < _EPS else float(
            np.mean((x - x.mean()) * (yv - yv.mean())) / (sx * sy))
    else:
        assort = 0.0
    return np.array([n, density, deg.mean() if n else 0.0, clustering, assort], dtype=float)
