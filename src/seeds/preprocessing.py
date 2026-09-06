"""Fold-local preprocessing.

Everything in this module takes ``train_idx`` explicitly.  There is deliberately
no "fit on everything" convenience function: the only way to obtain a scaler here
is to say which rows it may look at.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Standardiser:
    """Column-wise standardisation fitted on a subset of rows."""

    mean: np.ndarray = field(default_factory=lambda: np.zeros(0))
    scale: np.ndarray = field(default_factory=lambda: np.ones(0))
    eps: float = 1e-8

    def fit(self, x: np.ndarray, train_idx: np.ndarray) -> "Standardiser":
        sub = np.asarray(x)[train_idx]
        self.mean = sub.mean(axis=0)
        sd = sub.std(axis=0)
        self.scale = np.where(sd > self.eps, sd, 1.0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x) - self.mean) / self.scale

    def fit_transform(self, x: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
        return self.fit(x, train_idx).transform(x)


def one_hot(values: np.ndarray, vocabulary: dict[int, int]) -> np.ndarray:
    """One-hot encode with a *given* vocabulary; unknown values map to all-zero."""
    out = np.zeros((len(values), len(vocabulary)))
    for i, v in enumerate(values):
        j = vocabulary.get(int(v))
        if j is not None:
            out[i, j] = 1.0
    return out


def capped_degree_vocabulary(cap: int = 30) -> dict[int, int]:
    """Degree vocabulary with a fixed a-priori cap (never fitted on data)."""
    return {d: d for d in range(cap + 1)}


def clip_outliers(x: np.ndarray, train_idx: np.ndarray, q: float = 0.999) -> np.ndarray:
    """Clip to training-set quantiles, so held-out extremes cannot set the range."""
    lo = np.quantile(np.asarray(x)[train_idx], 1 - q, axis=0)
    hi = np.quantile(np.asarray(x)[train_idx], q, axis=0)
    return np.clip(x, lo, hi)
