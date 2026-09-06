"""Gram-matrix constructions for SEEDS, HEADS and the baseline methods.

Every builder receives ``train_idx`` and fits *nothing* on the remaining rows.
Builders return ``(K, info)`` where ``info`` carries diagnostics that end up in
the result files (PSD status, transport convergence, feature dimension, ...).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .data import AttrGraph
from .heads import HeadsParams, heads_embeddings, heads_gram, median_gamma
from .psd import normalize_gram
from .transport import (
    TransportDiagnostics,
    make_projections,
    prototype_features,
    sinkhorn_cost,
    sliced_projection_quantiles,
    squared_cost,
)

_EPS = 1e-12


# --------------------------------------------------------------------------- #
# generic helpers
# --------------------------------------------------------------------------- #
def rbf_from_sqdist(d2: np.ndarray, gamma: float) -> np.ndarray:
    """``exp(-gamma * d2)``.  ``gamma`` here is the *inverse-square-length-scale*
    convention (scikit-learn), not the paper's ``1/gamma^2``."""
    k = np.exp(-gamma * np.clip(d2, 0.0, None))
    return 0.5 * (k + k.T)


def sqdist_from_features(x: np.ndarray) -> np.ndarray:
    sq = (x * x).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (x @ x.T)
    np.maximum(d2, 0.0, out=d2)
    np.fill_diagonal(d2, 0.0)
    return 0.5 * (d2 + d2.T)


def median_heuristic_gamma(d2: np.ndarray, train_idx: np.ndarray) -> float:
    """``1 / median(d2)`` over training pairs only."""
    sub = d2[np.ix_(train_idx, train_idx)]
    iu = np.triu_indices(sub.shape[0], 1)
    med = float(np.median(sub[iu])) if iu[0].size else 1.0
    return 1.0 / max(med, _EPS)


# --------------------------------------------------------------------------- #
# HEADS
# --------------------------------------------------------------------------- #
def heads_kernel(
    graphs: Sequence[AttrGraph],
    feats: Sequence[np.ndarray],
    params: HeadsParams,
    train_idx: np.ndarray,
    phi: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """HEADS Gram matrix.  ``phi`` may be supplied to reuse a cached embedding."""
    if phi is None:
        phi = heads_embeddings(list(graphs), list(feats), params)
    gamma = (
        median_gamma(phi, train_idx) if params.gamma == "median" else float(params.gamma)
    )
    k = heads_gram(phi, gamma, normalize=params.normalize_kernel,
                   convention=params.gamma_convention)
    return k, {
        "gamma_used": gamma,
        "embedding_dim": int(phi.shape[1]),
        "embedding_rank": int(np.linalg.matrix_rank(phi, tol=1e-8)),
    }


# --------------------------------------------------------------------------- #
# simple sanity baselines
# --------------------------------------------------------------------------- #
def size_features(graphs: Sequence[AttrGraph]) -> np.ndarray:
    """``[n, m, density, mean_degree, max_degree]`` -- the "is the task trivial?" probe."""
    rows = []
    for g in graphs:
        deg = g.degrees
        dens = 0.0 if g.n < 2 else 2.0 * g.m / (g.n * (g.n - 1))
        rows.append([g.n, g.m, dens, deg.mean() if g.n else 0.0,
                     deg.max() if g.n else 0.0])
    return np.asarray(rows, dtype=float)


def degree_histogram_features(graphs: Sequence[AttrGraph], cap: int = 30) -> np.ndarray:
    rows = []
    for g in graphs:
        d = np.minimum(g.degrees, cap)
        h = np.bincount(d, minlength=cap + 1).astype(float)
        rows.append(h / max(h.sum(), 1.0))
    return np.asarray(rows)


def label_histogram_features(graphs: Sequence[AttrGraph], feats: Sequence[np.ndarray]) -> np.ndarray:
    """Mean node-feature vector per graph (the "attributes only, no structure"
    control)."""
    return np.vstack([f.mean(axis=0) if f.size else np.zeros(feats[0].shape[1])
                      for f in feats])


def features_to_kernel(
    x: np.ndarray, train_idx: np.ndarray, kind: str = "rbf", gamma: float | str = "median"
) -> tuple[np.ndarray, dict]:
    """Standardise on train rows, then build a linear or RBF Gram matrix."""
    mu = x[train_idx].mean(axis=0)
    sd = x[train_idx].std(axis=0)
    xs = (x - mu) / np.where(sd > 1e-8, sd, 1.0)
    if kind == "linear":
        k = xs @ xs.T
        return normalize_gram(k), {"gamma_used": None, "feature_dim": int(x.shape[1])}
    d2 = sqdist_from_features(xs)
    g = median_heuristic_gamma(d2, train_idx) if gamma == "median" else float(gamma)
    return rbf_from_sqdist(d2, g), {"gamma_used": float(g), "feature_dim": int(x.shape[1])}


def seeds_kernel(
    blocks: dict[str, np.ndarray],
    train_idx: np.ndarray,
    use_blocks: tuple[str, ...] | None = None,
    combine: str = "sum",
    block_weights: dict[str, float] | None = None,
    gamma: float | str = "median",
    kernel: str = "rbf",
    normalize: bool = True,
) -> tuple[np.ndarray, dict]:
    """Gram matrix of the SEEDS feature map.

    Two provably positive-semidefinite combination rules, as for any explicit
    map: ``concat`` standardises each block on the training rows, concatenates
    and applies a linear or Gaussian kernel; ``sum`` builds one Gaussian kernel
    per block and takes a nonnegative combination.  Standardisation and the
    median-heuristic bandwidth use ``train_idx`` rows only, which is the fix for
    the degenerate fixed bandwidth of the published HEADS configuration.
    """
    # canonical order for the blocks we ship, then any further block in sorted
    # order, so that adding a block never silently reorders the concatenation
    canonical = ("entropy", "strata", "attrmean", "weighted", "size")
    names = [b for b in canonical if b in blocks]
    names += sorted(b for b in blocks if b not in canonical)
    if use_blocks is not None:
        names = [b for b in names if b in use_blocks]
    if not names:
        raise ValueError(f"no SEEDS blocks selected from {sorted(blocks)}")

    info: dict = {"blocks_used": names, "combine": combine}
    std: dict[str, np.ndarray] = {}
    for b in names:
        x = blocks[b]
        mu = x[train_idx].mean(axis=0)
        sd = x[train_idx].std(axis=0)
        std[b] = (x - mu) / np.where(sd > 1e-8, sd, 1.0)
        info[f"dim_{b}"] = int(x.shape[1])

    if combine == "concat":
        x = np.hstack([std[b] / np.sqrt(max(std[b].shape[1], 1)) for b in names])
        if kernel == "linear":
            k = x @ x.T
            info["gamma_used"] = None
        else:
            d2 = sqdist_from_features(x)
            g = median_heuristic_gamma(d2, train_idx) if gamma == "median" else float(gamma)
            k = rbf_from_sqdist(d2, g)
            info["gamma_used"] = float(g)
        info["feature_dim"] = int(x.shape[1])
        return (normalize_gram(k) if normalize else 0.5 * (k + k.T)), info

    comps, betas, gammas = [], [], {}
    for b in names:
        d2 = sqdist_from_features(std[b] / np.sqrt(max(std[b].shape[1], 1)))
        g = median_heuristic_gamma(d2, train_idx) if gamma == "median" else float(gamma)
        gammas[b] = float(g)
        comps.append(rbf_from_sqdist(d2, g))
        betas.append(float((block_weights or {}).get(b, 1.0)))
    if any(w < 0 for w in betas):
        raise ValueError("SEEDS block weights must be nonnegative for the PSD guarantee")
    info["gamma_per_block"] = gammas
    info["feature_dim"] = int(sum(std[b].shape[1] for b in names))
    k = sum(w * c for w, c in zip(betas, comps)) / max(sum(betas), 1e-12)
    return (normalize_gram(k) if normalize else 0.5 * (k + k.T)), info
