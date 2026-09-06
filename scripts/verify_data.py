"""Cross-check loaded datasets against the statistics published in HEADS Table 1.

Writes ``results/processed/dataset_stats.csv`` and
``results/processed/dataset_verification.csv``.  Any mismatch is reported, never
silently corrected.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from seeds.data import CORE_DATASETS, EXTENSION_DATASETS, dataset_statistics, load_dataset
from seeds.utils import atomic_write_json, environment_report

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "processed"

#: values transcribed verbatim from HEADS (Kiouche et al., PRL 2025), Table 1
PAPER_TABLE1 = {
    "MUTAG": dict(n_graphs=188, n_classes=2, imbalance_ratio=1.98, avg_nodes=17.93, avg_edges=19.79),
    "AIDS": dict(n_graphs=2000, n_classes=2, imbalance_ratio=4.0, avg_nodes=15.59, avg_edges=16.20),
    "ENZYMES": dict(n_graphs=600, n_classes=6, imbalance_ratio=1.0, avg_nodes=32.46, avg_edges=62.14),
    "MSRC_21C": dict(n_graphs=209, n_classes=17, imbalance_ratio=29.0, avg_nodes=40.28, avg_edges=96.60),
    "PROTEINS": dict(n_graphs=1113, n_classes=2, imbalance_ratio=1.47, avg_nodes=39.05, avg_edges=72.82),
    "PTC_MR": dict(n_graphs=344, n_classes=2, imbalance_ratio=1.24, avg_nodes=14.29, avg_edges=14.69),
}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, checks = [], []
    for name in CORE_DATASETS + EXTENSION_DATASETS:
        graphs, y = load_dataset(name)
        st = dataset_statistics(name, graphs, y)
        st["suite"] = "core" if name in CORE_DATASETS else "extension"
        rows.append(st)
        if name in PAPER_TABLE1:
            for key, want in PAPER_TABLE1[name].items():
                got = st[key]
                tol = 0.02 * max(abs(want), 1.0)
                checks.append(
                    dict(dataset=name, quantity=key, paper=want, measured=got,
                         abs_diff=round(abs(got - want), 4),
                         agrees=bool(abs(got - want) <= tol))
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dataset_stats.csv", index=False)
    ck = pd.DataFrame(checks)
    ck.to_csv(OUT / "dataset_verification.csv", index=False)
    atomic_write_json(OUT / "environment.json", environment_report())

    print(df[["dataset", "suite", "n_graphs", "n_classes", "imbalance_ratio", "avg_nodes",
              "avg_edges", "max_nodes", "feature_policy", "feature_dim",
              "n_disconnected_graphs"]].to_string(index=False))
    bad = ck[~ck.agrees]
    print(f"\nHEADS Table-1 cross-check: {len(ck) - len(bad)}/{len(ck)} agree within 2%")
    if len(bad):
        print(bad.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
