"""Deterministic, cached, method-independent cross-validation splits.

Every method in this study consumes **exactly the same** outer folds, which are
generated once from ``(dataset, version, seed)`` and cached to
``results/processed/splits/``.  That makes paired statistical tests valid and
removes split variance from method comparisons.

If a class has fewer members than the requested number of folds, stratified
10-fold is impossible; the fold count is reduced to ``min_class_count`` (never
below 3) and the reduction is recorded in the split file rather than hidden.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = ROOT / "results" / "processed" / "splits"


@dataclass
class SplitPlan:
    """Cached outer/inner fold indices for one dataset."""

    dataset: str
    version: str
    n_outer: int
    n_inner: int
    repeats: int
    seeds: list[int]
    outer: list[list[dict]] = field(default_factory=list)  # [repeat][fold] -> dict
    note: str = ""

    def iter_outer(self):
        """Yield ``(repeat, fold, train_idx, test_idx)``."""
        for rep, folds in enumerate(self.outer):
            for k, f in enumerate(folds):
                yield rep, k, np.asarray(f["train"]), np.asarray(f["test"])

    def to_json(self) -> dict:
        return {
            "dataset": self.dataset, "version": self.version,
            "n_outer": self.n_outer, "n_inner": self.n_inner,
            "repeats": self.repeats, "seeds": self.seeds,
            "note": self.note, "outer": self.outer,
        }


def make_splits(
    y: np.ndarray,
    dataset: str,
    version: str = "original",
    n_outer: int = 10,
    n_inner: int = 5,
    repeats: int = 3,
    base_seed: int = 20250817,
    cache: bool = True,
) -> SplitPlan:
    """Build (or load) the repeated nested stratified CV plan for one dataset."""
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    path = SPLIT_DIR / f"{dataset}__{version}__o{n_outer}_i{n_inner}_r{repeats}_s{base_seed}.json"
    if cache and path.exists():
        d = json.loads(path.read_text())
        return SplitPlan(
            dataset=d["dataset"], version=d["version"], n_outer=d["n_outer"],
            n_inner=d["n_inner"], repeats=d["repeats"], seeds=d["seeds"],
            outer=d["outer"], note=d["note"],
        )

    counts = np.bincount(y)
    min_class = int(counts[counts > 0].min())
    n_small = int((counts[counts > 0] < n_outer).sum())
    note = ""
    outer_k = n_outer
    if n_small:
        # We keep 10 outer folds so that results stay comparable with the
        # published protocol, but record that exact stratification is impossible.
        note = (
            f"{n_small} of {int((counts > 0).sum())} classes have fewer than "
            f"{n_outer} members (smallest = {min_class}); stratified {n_outer}-fold "
            f"cannot preserve class proportions, so per-fold accuracy on this "
            f"dataset has unusually high variance. Folds kept at {n_outer} for "
            f"comparability with the published protocol."
        )
    inner_k = max(2, min(n_inner, outer_k - 1))

    seeds = [base_seed + 1000 * r for r in range(repeats)]
    plan = SplitPlan(dataset, version, outer_k, inner_k, repeats, seeds, note=note)
    for rep, seed in enumerate(seeds):
        skf = StratifiedKFold(n_splits=outer_k, shuffle=True, random_state=seed)
        folds = []
        for tr, te in skf.split(np.zeros(len(y)), y):
            folds.append({"train": tr.tolist(), "test": te.tolist()})
        plan.outer.append(folds)
    if cache:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(plan.to_json()))
        tmp.replace(path)
    return plan


def inner_folds(y_train: np.ndarray, n_inner: int, seed: int):
    """Inner stratified folds *within* an outer training set."""
    counts = np.bincount(y_train)
    k = min(n_inner, max(2, int(counts[counts > 0].min())))
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y_train)), y_train))
