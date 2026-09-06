"""Statistical comparison of methods evaluated on identical folds.

Design decisions, made explicitly because they change conclusions:

* All tests are **paired** on the shared outer folds.  Cross-validation folds are
  not independent (training sets overlap), so a plain Wilcoxon test on fold
  scores is anti-conservative.  We therefore report, for every comparison, both
  the paired Wilcoxon signed-rank p-value and a **paired permutation** p-value
  (exact sign-flip enumeration when 2^k is small enough), and we accompany them
  with the effect size and a variance-corrected interval.
* Confidence intervals on the mean difference use the Nadeau-Bengio corrected
  resampled t statistic, which inflates the variance by ``1 + n_test/n_train`` to
  account for the overlap between training sets.
* Family-wise error across the multiple methods compared against a reference is
  controlled with Holm's step-down procedure.
* Across datasets we use the Friedman test on average ranks followed by Holm-
  corrected pairwise comparisons.  We deliberately do **not** draw a Nemenyi
  critical-difference diagram: with the small number of datasets available here
  the Nemenyi test has very low power and its critical distance is dominated by
  the number of methods, as discussed by Benavoli et al. (2016).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class Comparison:
    """Paired comparison of two methods on one dataset."""

    dataset: str
    method_a: str
    method_b: str
    n_folds: int
    mean_a: float
    mean_b: float
    mean_diff: float
    cohens_d_paired: float
    wilcoxon_p: float
    permutation_p: float
    nb_corrected_ci_low: float
    nb_corrected_ci_high: float
    n_wins_a: int
    n_ties: int

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def paired_permutation_p(diff: np.ndarray, n_perm: int = 20000, seed: int = 0) -> float:
    """Two-sided sign-flip permutation p-value for the mean paired difference.

    Exact enumeration when ``2^k <= n_perm``; Monte-Carlo otherwise.
    """
    d = np.asarray(diff, dtype=float)
    k = d.size
    if k == 0:
        return float("nan")
    obs = abs(d.mean())
    if 2 ** k <= n_perm:
        signs = np.array(list(itertools.product([-1, 1], repeat=k)))
        stat = np.abs((signs * d).mean(axis=1))
        return float((stat >= obs - 1e-15).mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, k))
    stat = np.abs((signs * d).mean(axis=1))
    return float((np.sum(stat >= obs - 1e-15) + 1) / (n_perm + 1))


def nadeau_bengio_ci(
    diff: np.ndarray, n_train: int, n_test: int, alpha: float = 0.05
) -> tuple[float, float]:
    """Corrected resampled t confidence interval for the mean paired difference.

    Variance inflated by ``1/k + n_test/n_train`` (Nadeau & Bengio, 2003), which
    is the standard correction for the dependence between cross-validation folds.
    """
    d = np.asarray(diff, dtype=float)
    k = d.size
    if k < 2:
        return (float("nan"), float("nan"))
    mean = d.mean()
    var = d.var(ddof=1)
    factor = 1.0 / k + (n_test / max(n_train, 1))
    se = np.sqrt(max(var * factor, 0.0))
    t = stats.t.ppf(1 - alpha / 2, df=k - 1)
    return (float(mean - t * se), float(mean + t * se))


def compare(
    dataset: str, name_a: str, scores_a: np.ndarray, name_b: str, scores_b: np.ndarray,
    n_train: int = 0, n_test: int = 0,
) -> Comparison:
    """Full paired comparison of two methods on identical folds."""
    a = np.asarray(scores_a, float)
    b = np.asarray(scores_b, float)
    k = min(a.size, b.size)
    a, b = a[:k], b[:k]
    d = a - b
    sd = d.std(ddof=1) if k > 1 else 0.0
    dz = float(d.mean() / sd) if sd > 1e-12 else 0.0
    if np.allclose(d, 0):
        w_p = 1.0
    else:
        try:
            w_p = float(stats.wilcoxon(a, b, zero_method="wilcox").pvalue)
        except ValueError:
            w_p = 1.0
    lo, hi = nadeau_bengio_ci(d, n_train or k, n_test or 1)
    return Comparison(
        dataset=dataset, method_a=name_a, method_b=name_b, n_folds=k,
        mean_a=float(a.mean()), mean_b=float(b.mean()), mean_diff=float(d.mean()),
        cohens_d_paired=dz, wilcoxon_p=w_p, permutation_p=paired_permutation_p(d),
        nb_corrected_ci_low=lo, nb_corrected_ci_high=hi,
        n_wins_a=int((d > 0).sum()), n_ties=int((d == 0).sum()),
    )


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (monotone, family-wise error controlled)."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, (key, p) in enumerate(items):
        val = min(1.0, (m - i) * p)
        running = max(running, val)
        adjusted[key] = running
    return adjusted


def friedman(score_matrix: np.ndarray, method_names: list[str]) -> dict:
    """Friedman test over datasets x methods mean scores, plus average ranks.

    ``score_matrix[i, j]`` is the score of method ``j`` on dataset ``i``.
    """
    m = np.asarray(score_matrix, float)
    n_datasets, n_methods = m.shape
    ranks = np.apply_along_axis(lambda r: stats.rankdata(-r), 1, m)
    avg = ranks.mean(axis=0)
    out = {
        "n_datasets": int(n_datasets), "n_methods": int(n_methods),
        "average_ranks": {n: float(r) for n, r in zip(method_names, avg)},
    }
    if n_datasets >= 2 and n_methods >= 3:
        stat, p = stats.friedmanchisquare(*[m[:, j] for j in range(n_methods)])
        out["friedman_statistic"] = float(stat)
        out["friedman_p"] = float(p)
        # Iman-Davenport correction (better calibrated than the chi-square form)
        chi = float(stat)
        denom = n_datasets * (n_methods - 1) - chi
        if denom > 0:
            f_stat = (n_datasets - 1) * chi / denom
            out["iman_davenport_F"] = float(f_stat)
            out["iman_davenport_p"] = float(
                1 - stats.f.cdf(f_stat, n_methods - 1, (n_methods - 1) * (n_datasets - 1)))
    else:
        out["friedman_p"] = None
        out["note"] = "too few datasets/methods for a meaningful Friedman test"
    out["power_caveat"] = (
        f"with only {n_datasets} datasets the Friedman test and any post-hoc "
        "procedure have low power; average ranks are reported descriptively"
    )
    return out
