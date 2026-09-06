"""Time the full COLLAB profile stage on an otherwise idle machine.

A 120-graph random sample puts the descriptor at ~180 ms per graph, which
extrapolates to about a quarter of an hour for the 5000 graphs.  An earlier
end-to-end run did not finish in four hours, but it shared two cores with
another job and the two figures were never reconciled.  Rather than publish
either number on its own we measure the full stage directly, alone on the
machine, and report what it actually costs.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from seeds.data import load_dataset, node_features, REGISTRY  # noqa: E402
from seeds.seeds import SeedsConfig, node_entropy_profiles  # noqa: E402

g, _ = load_dataset("COLLAB", "original")
node_features(g, REGISTRY["COLLAB"])
cfg = SeedsConfig()
sizes = np.array([x.n for x in g])
edges = np.array([x.m for x in g])
t0 = time.perf_counter()
per = np.zeros(len(g))
for i, x in enumerate(g):
    s = time.perf_counter()
    node_entropy_profiles(x, cfg)
    per[i] = time.perf_counter() - s
    if (i + 1) % 250 == 0:
        el = time.perf_counter() - t0
        print(f"  {i+1}/{len(g)}  elapsed {el/60:.1f} min  "
              f"projected {el/(i+1)*len(g)/60:.1f} min", flush=True)
total = time.perf_counter() - t0
out = {
    "dataset": "COLLAB", "version": "original", "n_graphs": len(g),
    "total_seconds": total, "ms_per_graph_mean": 1000 * float(per.mean()),
    "ms_per_graph_median": 1000 * float(np.median(per)),
    "ms_per_graph_p95": 1000 * float(np.percentile(per, 95)),
    "ms_per_graph_max": 1000 * float(per.max()),
    "share_of_time_in_slowest_5pct": float(per[per >= np.percentile(per, 95)].sum() / per.sum()),
    "corr_time_vs_edges": float(np.corrcoef(per, edges)[0, 1]),
    "corr_time_vs_nodes": float(np.corrcoef(per, sizes)[0, 1]),
    "note": "single process, otherwise idle two-core machine",
}
p = ROOT / "results" / "processed" / "collab_profile_timing.json"
p.write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
