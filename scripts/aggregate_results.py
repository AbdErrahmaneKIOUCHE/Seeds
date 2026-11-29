"""Collect every ``results/raw/*.json`` into tidy tables and run the statistics.

Outputs (all machine-readable):

* ``results/processed/results_long.csv``   one row per (method, dataset, fold)
* ``results/processed/results_summary.csv`` one row per (method, dataset)
* ``results/processed/psd_diagnostics.csv``
* ``results/processed/pairwise_tests.csv``  paired tests vs HEADS and vs the best baseline
* ``results/processed/across_dataset.json`` Friedman + average ranks
* ``results/processed/reproduction.csv``    measured vs published HEADS accuracy
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seeds.statistics import compare, friedman, holm  # noqa: E402
from seeds.utils import UNPUBLISHED_METHOD_PREFIXES, atomic_write_json  # noqa: E402

RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "processed"

#: accuracies transcribed verbatim from HEADS (Kiouche et al., PRL 2025), Tables 5-6
PUBLISHED_HEADS = {
    "MUTAG": (91.5, 0.5), "ENZYMES": (58.93, 0.49), "PTC_MR": (64.02, 0.78),
    "PROTEINS": (73.76, 0.63), "AIDS": (98.59, 0.13), "MSRC_21C": (69.06, 0.79),
}
#: best competing kernel reported in the same tables, for context
PUBLISHED_BEST_OTHER = {
    "MUTAG": ("NH", 90.15), "ENZYMES": ("ENZYMES/SP", 62.03), "PTC_MR": ("WL-OA", 66.79),
    "PROTEINS": ("SP", 76.74), "AIDS": ("SP", 99.59), "MSRC_21C": ("SP", 85.72),
}
#: the family each method belongs to, for the result tables
FAMILY = {
    "majority": "sanity", "size_features": "sanity", "degree_hist": "sanity",
    "attr_mean": "sanity", "VH": "sanity",
    "WL-1": "kernel", "WL-2": "kernel", "WL-3": "kernel", "WL-5": "kernel",
    "WL-OA-3": "kernel", "SP": "kernel", "GS": "kernel", "NH": "kernel", "NSPD": "kernel",
    "wwl": "OT kernel",
    "heads": "HEADS", "heads_paper": "HEADS", "heads_paper_scaleconv": "HEADS",
    "heads_constant_w": "HEADS ablation",
}


def load_all() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    long_rows, summ_rows, psd_rows = [], [], []
    for path in sorted(RAW.glob("*.json")):
        try:
            d = json.loads(path.read_text())
        except Exception:
            continue
        if "summary" not in d:
            # A machine-written record of a run that did NOT happen (out of
            # memory, wall-clock budget, infeasible pair count).  It carries a
            # reason instead of folds and belongs in the status tables, not in
            # the accuracy aggregation.  Skipping it silently would be worse
            # than crashing, so say so.
            if d.get("status") in ("not_completed", "not_run"):
                print(f"  [not run] {path.name}: {d.get('reason', 'unspecified')}")
            else:
                print(f"  [skipped] {path.name}: no summary and no status")
            continue
        s = d["summary"]
        ds, ver, method = s["dataset"], s["version"], s["method"]
        if method.startswith(UNPUBLISHED_METHOD_PREFIXES):
            continue  # unpublished methods are never aggregated (see make_seeds_tables.py)
        summ_rows.append({**s, "family": FAMILY.get(method, "GNN" if method.startswith("GNN") else "other"),
                          "protocol_note": (d.get("info") or {}).get("protocol_note", "")})
        for f in d["folds"]:
            long_rows.append({
                "dataset": ds, "version": ver, "method": method,
                "repeat": f["repeat"], "fold": f["fold"], "accuracy": f["accuracy"],
                "balanced_accuracy": f["balanced_accuracy"], "macro_f1": f["macro_f1"],
                "roc_auc": f["roc_auc"], "n_train": f["n_train"], "n_test": f["n_test"],
                "chosen_config": (f.get("chosen") or {}).get("config"),
                "chosen_C": (f.get("chosen") or {}).get("C"),
            })
        for label, rep in (d.get("psd") or {}).items():
            psd_rows.append({"dataset": ds, "version": ver, "method": method,
                             "config": label, **rep})
    return (pd.DataFrame(long_rows), pd.DataFrame(summ_rows), pd.DataFrame(psd_rows))


def fold_scores(long: pd.DataFrame, ds: str, ver: str, method: str,
                metric: str = "accuracy") -> np.ndarray:
    sub = long[(long.dataset == ds) & (long.version == ver) & (long.method == method)]
    sub = sub.sort_values(["repeat", "fold"])
    return sub[metric].to_numpy()


def merge_ablations() -> None:
    """Concatenate every ``ablations*.csv`` shard into one tidy table.

    Ablation studies are run in separate invocations (design, controls, noise) so
    that each can be resumed independently; the table generator consumes a single
    file.  Later shards win on duplicate (study, dataset, variant) rows, so a
    re-run of a study supersedes its earlier output.
    """
    shards = sorted(OUT.glob("ablations_*.csv"))
    if not shards:
        return
    frames = []
    for f in shards:
        try:
            d = pd.read_csv(f)
            d["_shard"] = f.name
            frames.append(d)
        except Exception:
            continue
    if not frames:
        return
    df = pd.concat(frames, ignore_index=True)
    keys = [c for c in ("study", "dataset", "variant", "level") if c in df.columns]
    df = df.drop_duplicates(subset=keys, keep="last")
    df.to_csv(OUT / "ablations.csv", index=False)
    print(f"merged {len(shards)} ablation shards -> ablations.csv ({len(df)} rows)")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    merge_ablations()
    long, summ, psd = load_all()
    if long.empty:
        print("no results yet")
        return 1
    long.to_csv(OUT / "results_long.csv", index=False)
    summ.sort_values(["dataset", "accuracy_mean"], ascending=[True, False]).to_csv(
        OUT / "results_summary.csv", index=False)
    if not psd.empty:
        psd.to_csv(OUT / "psd_diagnostics.csv", index=False)

    # ---------------- paired comparisons on shared folds ------------------- #
    rows = []
    #: methods that are "ours" and therefore excluded when picking the strongest
    #: competing baseline to compare against
    OURS = ("seeds", "heads")
    for (ds, ver), grp in summ.groupby(["dataset", "version"]):
        methods = sorted(grp.method.unique())
        # references: the proposed kernel, the prior entropy kernel, and the
        # strongest method that is neither
        others = grp[~grp.method.str.startswith(OURS) & (~grp.method.str.startswith("GNN-"))]
        best_other = (others.sort_values("accuracy_mean", ascending=False).method.iloc[0]
                      if len(others) else None)
        n_train = int(long[(long.dataset == ds) & (long.version == ver)].n_train.median())
        n_test = int(long[(long.dataset == ds) & (long.version == ver)].n_test.median())
        refs = [m for m in ("heads", best_other) if m and m in methods]
        for ref in dict.fromkeys(refs):
            ref_scores = fold_scores(long, ds, ver, ref)
            pvals, comps = {}, {}
            for m in methods:
                if m == ref:
                    continue
                a = fold_scores(long, ds, ver, m)
                if a.size == 0 or ref_scores.size == 0 or a.size != ref_scores.size:
                    continue
                c = compare(ds, m, a, ref, ref_scores, n_train, n_test)
                comps[m] = c
                pvals[m] = c.permutation_p
            adj = holm(pvals) if pvals else {}
            for m, c in comps.items():
                rows.append({**c.as_dict(), "version": ver, "reference": ref,
                             "holm_adjusted_p": adj.get(m),
                             "significant_holm_0.05": bool(adj.get(m, 1.0) < 0.05)})
    tests = pd.DataFrame(rows)
    if not tests.empty:
        tests.to_csv(OUT / "pairwise_tests.csv", index=False)

    # ---------------- across-dataset ranking ------------------------------ #
    # Ablation variants are not competing methods; they are excluded from the
    # across-dataset ranking (they appear in the ablation table instead).
    ABLATIONS = ("seeds_", "heads_paper", "heads_constant_w")
    rank_src = summ[(summ.version == "original")
                    & (~summ.method.str.startswith(ABLATIONS))
                    & (~summ.method.str.startswith("GNN-"))]
    pivot = rank_src.pivot_table(
        index="dataset", columns="method", values="accuracy_mean")
    # Restrict to the datasets on which the proposed method has a result, so that
    # it appears in the ranking; then keep the methods that are complete on those
    # datasets.  Datasets missing most methods are dropped first.
    lead = "seeds"
    if lead in pivot.columns:
        pivot = pivot.loc[pivot[lead].notna()]
    keep_rows = pivot.notna().sum(axis=1)
    if len(keep_rows):
        pivot = pivot.loc[keep_rows >= 0.6 * keep_rows.max()]
    core = pivot.dropna(axis=1)
    across = {}
    if core.shape[0] >= 2 and core.shape[1] >= 3:
        across = friedman(core.to_numpy(), list(core.columns))
        across["datasets"] = list(core.index)
    else:
        across = {"note": "not enough complete (method x dataset) cells for a Friedman test",
                  "n_datasets": int(core.shape[0]), "n_methods": int(core.shape[1])}
    atomic_write_json(OUT / "across_dataset.json", across)

    # ---------------- reproduction table ---------------------------------- #
    rep_rows = []
    name_map = {"PROTEINS_full": "PROTEINS"}
    # One row per (dataset, release): the original and the deduplicated releases
    # of a dataset are different benchmarks and must not overwrite each other.
    for ds, ver in sorted(set(zip(summ.dataset, summ.version)),
                          key=lambda dv: (dv[1] != "original", dv[0])):
        key = name_map.get(ds, ds)
        if key not in PUBLISHED_HEADS:
            continue
        pub, pub_sd = PUBLISHED_HEADS[key]
        for method in ("heads", "heads_paper", "heads_paper_scaleconv"):
            r = summ[(summ.dataset == ds) & (summ.version == ver) & (summ.method == method)]
            if r.empty:
                continue
            meas = 100 * float(r.accuracy_mean.iloc[0])
            meas_sd = 100 * float(r.accuracy_std.iloc[0])
            rep_rows.append({
                "dataset": ds, "version": ver, "published_dataset_name": key, "variant": method,
                "published_accuracy": pub, "published_pm": pub_sd,
                "measured_accuracy": round(meas, 2), "measured_fold_std": round(meas_sd, 2),
                "difference": round(meas - pub, 2),
                "published_best_other": PUBLISHED_BEST_OTHER.get(key, (None, None))[0],
                "published_best_other_accuracy": PUBLISHED_BEST_OTHER.get(key, (None, None))[1],
            })
    if rep_rows:
        pd.DataFrame(rep_rows).to_csv(OUT / "reproduction.csv", index=False)

    print(summ.sort_values(["dataset", "accuracy_mean"], ascending=[True, False])[
        ["dataset", "method", "family", "accuracy_mean", "accuracy_std",
         "balanced_accuracy_mean", "macro_f1_mean", "n_folds"]].to_string(index=False))
    print(f"\n{len(summ)} (method, dataset) results; {len(tests)} paired comparisons")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
