"""Nested cross-validation driver for precomputed-kernel methods.

Protocol (identical for every method):

* outer folds come from :mod:`seeds.splits` and are **shared** across methods;
* inside each outer training block, an inner stratified CV selects *all*
  hyperparameters -- the kernel configuration, the SVM ``C``, and any PSD
  correction -- by mean inner-validation score;
* the selected configuration is refitted on the whole outer training block and
  evaluated once on the untouched outer test block.

A kernel builder is a callable ``(train_idx) -> (K, info)``.  It may fit scalers,
prototypes or bandwidths, but only on ``train_idx``.  Builders are cached per
(configuration, train_idx) so that the inner loop does not recompute them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.svm import SVC

from .psd import correct_gram, psd_report
from .splits import SplitPlan, inner_folds
from .utils import get_logger

LOG = get_logger(__name__)

KernelBuilder = Callable[[np.ndarray], tuple[np.ndarray, dict]]

DEFAULT_C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)


@dataclass
class FoldResult:
    """Outcome of one outer fold."""

    repeat: int
    fold: int
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    roc_auc: float | None
    chosen: dict
    fit_seconds: float
    predict_seconds: float
    n_train: int
    n_test: int


@dataclass
class MethodResult:
    """All folds of one (method, dataset) pair plus diagnostics."""

    method: str
    dataset: str
    version: str
    folds: list[FoldResult] = field(default_factory=list)
    kernel_seconds: float = 0.0
    peak_rss_mb: float = 0.0
    psd: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    status: str = "ok"

    def summary(self) -> dict:
        acc = np.array([f.accuracy for f in self.folds])
        bal = np.array([f.balanced_accuracy for f in self.folds])
        f1 = np.array([f.macro_f1 for f in self.folds])
        aucs = [f.roc_auc for f in self.folds if f.roc_auc is not None]
        return {
            "method": self.method, "dataset": self.dataset, "version": self.version,
            "status": self.status,
            "accuracy_mean": float(acc.mean()) if acc.size else float("nan"),
            "accuracy_std": float(acc.std(ddof=1)) if acc.size > 1 else 0.0,
            "balanced_accuracy_mean": float(bal.mean()) if bal.size else float("nan"),
            "macro_f1_mean": float(f1.mean()) if f1.size else float("nan"),
            "roc_auc_mean": float(np.mean(aucs)) if aucs else None,
            "n_folds": len(self.folds),
            "kernel_seconds": self.kernel_seconds,
            "fit_seconds_mean": float(np.mean([f.fit_seconds for f in self.folds])) if self.folds else 0.0,
            "predict_seconds_mean": float(np.mean([f.predict_seconds for f in self.folds])) if self.folds else 0.0,
            "peak_rss_mb": self.peak_rss_mb,
        }

    def fold_scores(self) -> np.ndarray:
        return np.array([f.accuracy for f in self.folds])


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray | None,
             n_classes: int) -> tuple[float, float, float, float | None]:
    acc = accuracy_score(y_true, y_pred)
    bal = balanced_accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    auc = None
    if scores is not None and n_classes == 2 and len(np.unique(y_true)) == 2:
        try:
            auc = float(roc_auc_score(y_true, scores))
        except Exception:
            auc = None
    return float(acc), float(bal), float(f1), auc


def _fit_predict(
    k: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray, c: float,
    class_weight: str | None = None,
) -> tuple[np.ndarray, np.ndarray | None, float, float]:
    t0 = time.perf_counter()
    clf = SVC(C=c, kernel="precomputed", class_weight=class_weight)
    clf.fit(k[np.ix_(tr, tr)], y[tr])
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    ktest = k[np.ix_(te, tr)]
    pred = clf.predict(ktest)
    scores = None
    if len(clf.classes_) == 2:
        try:
            scores = clf.decision_function(ktest)
        except Exception:
            scores = None
    pred_s = time.perf_counter() - t1
    return pred, scores, fit_s, pred_s


def nested_cv(
    method: str,
    dataset: str,
    version: str,
    y: np.ndarray,
    plan: SplitPlan,
    builders: dict[str, KernelBuilder],
    c_grid: Sequence[float] = DEFAULT_C_GRID,
    corrections: Sequence[str] = ("none",),
    inner_metric: str = "accuracy",
    class_weight: str | None = None,
    max_repeats: int | None = None,
    log_every: int = 10,
) -> MethodResult:
    """Run the full nested CV for one method on one dataset.

    ``builders`` maps a *configuration label* to a kernel builder; the inner loop
    selects over ``builders x corrections x c_grid`` jointly.
    """
    res = MethodResult(method=method, dataset=dataset, version=version)
    n_classes = int(np.unique(y).size)
    scorer = balanced_accuracy_score if inner_metric == "balanced_accuracy" else accuracy_score
    total_kernel_time = 0.0
    psd_recorded = False
    fold_count = 0

    for rep, fold, tr, te in plan.iter_outer():
        if max_repeats is not None and rep >= max_repeats:
            continue
        y_tr = y[tr]
        inner = inner_folds(y_tr, plan.n_inner, seed=plan.seeds[rep] + 7 * fold)

        # build every candidate kernel once per outer fold (fitted on tr only)
        grams: dict[str, np.ndarray] = {}
        infos: dict[str, dict] = {}
        for label, builder in builders.items():
            t0 = time.perf_counter()
            k, info = builder(tr)
            total_kernel_time += time.perf_counter() - t0
            grams[label] = k
            infos[label] = info
            if not psd_recorded:
                res.psd[label] = psd_report(k).as_dict()
        psd_recorded = True

        best = (-np.inf, None)
        for label, k_raw in grams.items():
            for corr in corrections:
                k, corr_info = correct_gram(k_raw, tr, corr) if corr != "none" else (k_raw, {})
                for c in c_grid:
                    scores = []
                    for itr, ite in inner:
                        a, b = tr[itr], tr[ite]
                        pred, _, _, _ = _fit_predict(k, y, a, b, c, class_weight)
                        scores.append(scorer(y[b], pred))
                    mean_score = float(np.mean(scores))
                    if mean_score > best[0]:
                        best = (mean_score, (label, corr, c, corr_info))

        label, corr, c, corr_info = best[1]
        k = grams[label] if corr == "none" else correct_gram(grams[label], tr, corr)[0]
        pred, dec, fit_s, pred_s = _fit_predict(k, y, tr, te, c, class_weight)
        acc, bal, f1, auc = _metrics(y[te], pred, dec, n_classes)
        res.folds.append(FoldResult(
            repeat=rep, fold=fold, accuracy=acc, balanced_accuracy=bal, macro_f1=f1,
            roc_auc=auc, fit_seconds=fit_s, predict_seconds=pred_s,
            n_train=int(tr.size), n_test=int(te.size),
            chosen={"config": label, "correction": corr, "C": c,
                    "inner_score": best[0], **{k2: v for k2, v in infos[label].items()
                                               if not isinstance(v, (list, dict))}},
        ))
        fold_count += 1
        if log_every and fold_count % log_every == 0:
            LOG.info("%s/%s: %d folds done (last acc %.3f)", method, dataset, fold_count, acc)

    res.kernel_seconds = total_kernel_time
    return res
