"""Vertex-scaling and peak-memory measurement for the SEEDS descriptor.

Isolates the eigendecomposition term of the cost proposition by timing the
descriptor with the von Neumann channel enabled and disabled on synthetic
Erdos-Renyi graphs of growing order, and records peak resident memory per
dataset for the real runs.  Writes ``results/processed/seeds_scaling.json``.
"""
from __future__ import annotations
import json, resource, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from seeds.data import AttrGraph, load_dataset, node_features, REGISTRY  # noqa: E402
from seeds.seeds import SeedsConfig, build_seeds  # noqa: E402

RNG = np.random.default_rng(0)


def er_graph(n: int, avg_deg: float = 6.0) -> AttrGraph:
    p = min(1.0, avg_deg / max(n - 1, 1))
    iu = np.triu_indices(n, 1)
    keep = RNG.random(iu[0].size) < p
    e = np.stack([iu[0][keep], iu[1][keep]], axis=1).astype(np.int64)
    return AttrGraph(n=n, edges=e, y=0, node_attrs=RNG.normal(size=(n, 4)))


def peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main() -> int:
    out = {"vertex_scaling": [], "peak_memory": {}}

    # --- vertex scaling, vN channel on versus off ---------------------------
    for n in (50, 100, 200, 400, 800):
        graphs = [er_graph(n) for _ in range(20)]
        feats = [g.node_attrs for g in graphs]
        row = {"n_vertices": n, "n_graphs": len(graphs)}
        for tag, ch in (("with_vn", ("vn", "renyi2", "deg")),
                        ("without_vn", ("renyi2", "deg"))):
            cfg = SeedsConfig(channels=ch)
            t0 = time.perf_counter()
            build_seeds(graphs, feats, cfg)
            row[f"{tag}_ms_per_graph"] = 1000 * (time.perf_counter() - t0) / len(graphs)
        row["vn_share"] = 1 - row["without_vn_ms_per_graph"] / row["with_vn_ms_per_graph"]
        out["vertex_scaling"].append(row)
        print(f"  n={n:4d}  with vN {row['with_vn_ms_per_graph']:8.2f} ms/graph"
              f"   without {row['without_vn_ms_per_graph']:8.2f}"
              f"   vN share {100 * row['vn_share']:.0f}%")

    # --- peak memory of the descriptor stage, per dataset -------------------
    for ds in ("MUTAG", "ENZYMES", "MSRC_21C", "PROTEINS_full", "AIDS"):
        try:
            g, _ = load_dataset(ds, "original")
        except Exception as exc:                                    # noqa: BLE001
            out["peak_memory"][ds] = {"error": str(exc)}
            continue
        f = node_features(g, REGISTRY[ds])
        before = peak_mb()
        t0 = time.perf_counter()
        B = build_seeds(g, f, SeedsConfig())
        dt = time.perf_counter() - t0
        out["peak_memory"][ds] = {
            "n_graphs": len(g),
            "peak_rss_mb": peak_mb(),
            "peak_rss_increase_mb": max(0.0, peak_mb() - before),
            "descriptor_mb": sum(v.nbytes for v in B.values()) / 2 ** 20,
            "seconds": dt,
        }
        print(f"  {ds:14s} peak {peak_mb():7.0f} MB  descriptor "
              f"{out['peak_memory'][ds]['descriptor_mb']:.2f} MB  {dt:.1f}s")

    p = ROOT / "results" / "processed" / "seeds_scaling.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
