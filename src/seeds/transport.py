"""Optimal-transport comparisons between weighted point clouds of local descriptors.

Provided distances
------------------
``sinkhorn_cost``
    Entropic OT cost ``<P*, C>`` (log-domain, numerically stable).  **Biased**:
    ``S_eps(mu, mu) != 0``.
``sinkhorn_divergence``
    ``S_eps(mu, nu) - (S_eps(mu, mu) + S_eps(nu, nu)) / 2``: debiased, nonnegative
    in the usual regimes, and ``-> W_2^2`` as ``eps -> 0``.
``sliced_wasserstein``
    Mean over random 1-D projections of the 1-D Wasserstein-2 distance.  The
    projection directions are drawn once from a fixed seed and shared by every
    pair, which is what makes the resulting distance a well-defined metric on
    measures rather than a random variable per pair.
``prototype_features``
    Explicit finite-dimensional map: transport-to-prototype profiles.  No OT
    distance is used at prediction time, so the induced kernel is PSD by
    construction.

Convergence diagnostics (iterations used, whether the tolerance was met) are
returned so that non-converged pairs are reported rather than silently accepted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

try:  # optional dependency, guarded with a clear error
    import ot as pot
except Exception:  # pragma: no cover
    pot = None

_EPS = 1e-300


class MissingDependency(RuntimeError):
    """Raised when an optional backend is required but not installed."""


@dataclass
class TransportDiagnostics:
    """Counters aggregated across a Gram-matrix computation."""

    n_pairs: int = 0
    n_not_converged: int = 0
    n_nonfinite: int = 0
    max_iterations: int = 0
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "n_pairs": self.n_pairs,
            "n_not_converged": self.n_not_converged,
            "frac_not_converged": (self.n_not_converged / self.n_pairs) if self.n_pairs else 0.0,
            "n_nonfinite": self.n_nonfinite,
            "max_iterations": self.max_iterations,
            "notes": self.notes,
        }


def squared_cost(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Squared Euclidean cost matrix."""
    xx = (x * x).sum(1)[:, None]
    zz = (z * z).sum(1)[None, :]
    c = xx + zz - 2.0 * (x @ z.T)
    return np.maximum(c, 0.0)


def _log_sinkhorn(
    c: np.ndarray, a: np.ndarray, b: np.ndarray, eps: float,
    n_iter: int = 500, tol: float = 1e-9,
) -> tuple[np.ndarray, int, bool]:
    """Log-domain Sinkhorn.  Returns ``(transport_plan, iterations, converged)``."""
    log_a = np.log(np.maximum(a, _EPS))
    log_b = np.log(np.maximum(b, _EPS))
    f = np.zeros_like(a)
    g = np.zeros_like(b)
    m = -c / eps
    converged = False
    it = 0
    for it in range(1, n_iter + 1):
        f_prev = f
        f = eps * (log_a - _logsumexp(m + g[None, :] / eps, axis=1))
        g = eps * (log_b - _logsumexp(m + f[:, None] / eps, axis=0))
        if it % 10 == 0 and np.max(np.abs(f - f_prev)) < tol:
            converged = True
            break
    plan = np.exp(m + f[:, None] / eps + g[None, :] / eps)
    return plan, it, converged


def _logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
    mx = np.max(x, axis=axis, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    return np.squeeze(mx, axis=axis) + np.log(
        np.sum(np.exp(x - mx), axis=axis) + _EPS
    )


def sinkhorn_cost(
    x: np.ndarray, a: np.ndarray, z: np.ndarray, b: np.ndarray,
    eps: float = 0.1, n_iter: int = 500, diag: TransportDiagnostics | None = None,
) -> float:
    """Entropic OT cost ``<P*, C>`` (the *biased* Sinkhorn cost)."""
    if x.shape[0] == 0 or z.shape[0] == 0:
        return 0.0
    c = squared_cost(x, z)
    scale = max(c.max(), 1e-12)
    plan, it, conv = _log_sinkhorn(c / scale, a, b, eps, n_iter)
    val = float((plan * (c / scale)).sum() * scale)
    if diag is not None:
        diag.n_pairs += 1
        diag.n_not_converged += int(not conv)
        diag.max_iterations = max(diag.max_iterations, it)
        diag.n_nonfinite += int(not np.isfinite(val))
    return val if np.isfinite(val) else 0.0


def sinkhorn_divergence(
    x: np.ndarray, a: np.ndarray, z: np.ndarray, b: np.ndarray,
    eps: float = 0.1, n_iter: int = 500, diag: TransportDiagnostics | None = None,
    self_xx: float | None = None, self_zz: float | None = None,
) -> float:
    """Debiased Sinkhorn divergence ``S(mu,nu) - (S(mu,mu)+S(nu,nu))/2``.

    ``self_xx`` / ``self_zz`` may be supplied to reuse cached self-terms, which
    turns an ``O(n^2)`` Gram computation into ``O(n^2)`` cross terms plus ``O(n)``
    self terms.
    """
    cross = sinkhorn_cost(x, a, z, b, eps, n_iter, diag)
    sxx = self_xx if self_xx is not None else sinkhorn_cost(x, a, x, a, eps, n_iter, diag)
    szz = self_zz if self_zz is not None else sinkhorn_cost(z, b, z, b, eps, n_iter, diag)
    return float(max(cross - 0.5 * (sxx + szz), 0.0))


def make_projections(dim: int, n_proj: int, seed: int = 0) -> np.ndarray:
    """Fixed random unit directions shared by every pair (``(n_proj, dim)``)."""
    rng = np.random.default_rng(seed)
    p = rng.standard_normal((n_proj, dim))
    return p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)


def sliced_projection_quantiles(
    x: np.ndarray, a: np.ndarray, proj: np.ndarray, n_q: int = 64
) -> np.ndarray:
    """Quantile function of each 1-D projection of the measure ``(x, a)``.

    Stacking these quantile functions gives an **explicit Euclidean embedding**
    ``Q(mu)`` such that ``SW_2^2(mu, nu) = (1/L) ||Q(mu) - Q(nu)||^2`` up to the
    quantile-grid discretisation -- this is what makes the sliced radial kernel
    provably PSD (see the manuscript, Proposition 3).
    """
    if x.shape[0] == 0:
        return np.zeros((proj.shape[0], n_q))
    grid = (np.arange(n_q) + 0.5) / n_q
    out = np.empty((proj.shape[0], n_q))
    t = x @ proj.T                                   # (n_points, n_proj)
    for l in range(proj.shape[0]):
        order = np.argsort(t[:, l], kind="stable")
        vals = t[order, l]
        cw = np.cumsum(a[order])
        cw = cw / max(cw[-1], 1e-12)
        out[l] = vals[np.searchsorted(cw, grid, side="left").clip(0, vals.size - 1)]
    return out


def sliced_wasserstein(
    x: np.ndarray, a: np.ndarray, z: np.ndarray, b: np.ndarray,
    proj: np.ndarray, n_q: int = 64,
) -> float:
    """``SW_2^2`` via quantile embeddings (exact for the discretised quantiles)."""
    qx = sliced_projection_quantiles(x, a, proj, n_q)
    qz = sliced_projection_quantiles(z, b, proj, n_q)
    return float(((qx - qz) ** 2).mean())


def prototype_features(
    x: np.ndarray, a: np.ndarray, prototypes: np.ndarray, eps: float = 0.1,
    mode: str = "soft_assign",
) -> np.ndarray:
    """Map a weighted point cloud to a fixed-dimensional vector.

    ``soft_assign``
        Entropic-OT-style soft assignment of mass to prototypes:
        ``f_k = sum_i a_i softmax_k(-||z_i - p_k||^2 / eps)`` followed by the
        mass-weighted mean displacement to each prototype.  Deterministic given
        ``prototypes``; ``prototypes`` are fitted on training data only.
    ``mass``
        Soft assignment histogram only.
    """
    p = prototypes
    if x.shape[0] == 0:
        return np.zeros(p.shape[0] * (1 + (p.shape[1] if mode == "soft_assign" else 0)))
    c = squared_cost(x, p)
    logits = -c / max(eps, 1e-8)
    logits -= logits.max(axis=1, keepdims=True)
    w = np.exp(logits)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)     # (n_points, K)
    mass = (a[:, None] * w).sum(axis=0)                       # (K,)
    if mode == "mass":
        return mass
    # first-order term: mass-weighted mean displacement towards each prototype
    num = np.einsum("i,ik,id->kd", a, w, x)
    disp = num - mass[:, None] * p
    return np.concatenate([mass, disp.ravel()])
