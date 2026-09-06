"""Positive-semidefiniteness diagnostics and transparent spectral corrections.

Nothing here *proves* a kernel is PSD: eigenvalue checks on finitely many
matrices are diagnostics, and are labelled as such everywhere in the paper.
Proofs live in the manuscript and apply only to constructions that are PSD by
closure properties (inner products of explicit feature maps, Gaussian kernels on
Euclidean embeddings, nonnegative combinations of PSD kernels).

Corrections (``clip`` / ``flip`` / ``shift``) are computed **from the training
block only** and then applied consistently to the full matrix, so no test
information enters the correction.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal

import numpy as np

Correction = Literal["none", "clip", "flip", "shift"]


@dataclass
class PSDReport:
    """Spectral diagnostics of a Gram matrix."""

    n: int
    symmetry_error: float
    min_eigenvalue: float
    max_eigenvalue: float
    tolerance: float
    n_negative: int
    frac_negative: float
    negative_mass_ratio: float   # sum|neg| / sum|all|
    rank_numeric: int
    condition_number: float | None
    psd_within_tolerance: bool

    def as_dict(self) -> dict:
        return asdict(self)


def psd_report(k: np.ndarray, tol_scale: float = 1e-8) -> PSDReport:
    """Full spectral diagnostic of ``k``.

    The tolerance is ``tol_scale * max(1, ||K||_2)``, stated explicitly so that
    "numerically PSD" has a definite meaning.
    """
    n = k.shape[0]
    sym_err = float(np.abs(k - k.T).max()) if n else 0.0
    ks = 0.5 * (k + k.T)
    ev = np.linalg.eigvalsh(ks)
    spectral_norm = float(np.abs(ev).max()) if n else 0.0
    tol = tol_scale * max(1.0, spectral_norm)
    neg = ev < -tol
    total_mass = float(np.abs(ev).sum())
    pos = ev > tol
    cond = None
    if pos.sum() and ev[pos].min() > 0:
        cond = float(ev.max() / ev[pos].min())
    return PSDReport(
        n=n,
        symmetry_error=sym_err,
        min_eigenvalue=float(ev.min()) if n else 0.0,
        max_eigenvalue=float(ev.max()) if n else 0.0,
        tolerance=float(tol),
        n_negative=int(neg.sum()),
        frac_negative=float(neg.sum() / n) if n else 0.0,
        negative_mass_ratio=float(np.abs(ev[neg]).sum() / total_mass) if total_mass else 0.0,
        rank_numeric=int((np.abs(ev) > tol).sum()),
        condition_number=cond,
        psd_within_tolerance=bool(neg.sum() == 0),
    )


def correct_gram(
    k: np.ndarray, train_idx: np.ndarray, method: Correction = "clip"
) -> tuple[np.ndarray, dict]:
    """Make ``k`` PSD using a spectral transform fitted on the training block.

    The eigen-decomposition of ``K[train, train]`` defines the transform; the
    full matrix is then mapped through the induced linear operator, so test rows
    never influence the correction.  Returns ``(K_corrected, info)`` where
    ``info`` records the magnitude of the change.

    ``clip``   negative eigenvalues -> 0 (projection onto the PSD cone).
    ``flip``   negative eigenvalues -> their absolute value.
    ``shift``  add ``|lambda_min|`` to the diagonal of the training block.
    """
    if method == "none":
        return k, {"method": "none", "shift": 0.0, "relative_change": 0.0}

    ktr = 0.5 * (k[np.ix_(train_idx, train_idx)] + k[np.ix_(train_idx, train_idx)].T)
    w, v = np.linalg.eigh(ktr)
    lam_min = float(w.min())

    if method == "shift":
        s = max(0.0, -lam_min)
        out = k.copy()
        idx = np.arange(k.shape[0])
        out[idx, idx] = out[idx, idx] + s
        return out, {"method": "shift", "shift": s,
                     "relative_change": float(s / (np.abs(k).max() + 1e-12))}

    w_new = np.clip(w, 0.0, None) if method == "clip" else np.abs(w)
    # Test rows are expressed in the training eigenbasis and re-weighted, so the
    # correction is a linear operator estimated from the training block alone.
    pinv_ktr = np.linalg.pinv(ktr, rcond=1e-10)

    out = k.copy()
    tr = train_idx
    te = np.setdiff1d(np.arange(k.shape[0]), tr, assume_unique=False)
    ktr_corrected = (v * w_new) @ v.T
    out[np.ix_(tr, tr)] = ktr_corrected
    if te.size:
        # express test rows in the training eigenbasis, then re-weight
        b = k[np.ix_(te, tr)] @ pinv_ktr        # coordinates w.r.t. K_train
        out[np.ix_(te, tr)] = b @ ktr_corrected
        out[np.ix_(tr, te)] = out[np.ix_(te, tr)].T
        out[np.ix_(te, te)] = b @ ktr_corrected @ b.T
    out = 0.5 * (out + out.T)
    rel = float(np.abs(out - k).max() / (np.abs(k).max() + 1e-12))
    return out, {"method": method, "min_eig_train": lam_min,
                 "n_negative_train": int((w < 0).sum()), "relative_change": rel}


def normalize_gram(k: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """``K(i,j) / sqrt(K(i,i) K(j,j))`` with a nonnegative-diagonal guard."""
    d = np.sqrt(np.clip(np.diag(k), eps, None))
    out = k / np.outer(d, d)
    return 0.5 * (out + out.T)


def center_gram(k: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    """Kernel centering using training-set means only."""
    n = k.shape[0]
    ktr_rows = k[:, train_idx]
    mu_col = ktr_rows.mean(axis=1, keepdims=True)          # (n, 1)
    mu_all = k[np.ix_(train_idx, train_idx)].mean()
    out = k - mu_col - mu_col.T + mu_all
    return 0.5 * (out + out.T)
