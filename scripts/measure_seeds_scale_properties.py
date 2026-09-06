"""Invariance, back-off behaviour and cost on the large social datasets.

The manuscript currently states that the region cap never binds on the seven
small benchmarks, so the radius back-off is a worst-case guarantee that the
experiments do not exercise.  REDDIT-BINARY (430 vertices per graph on average)
and COLLAB (2457 edges per graph on average) do exercise it.  This script
measures, on those two datasets:

* how often the back-off fires, i.e. the distribution of the effective radius;
* whether the map is still exactly invariant under relabelling *when* it fires,
  which is the case the proposition is about and the one the small datasets
  could not test;
* descriptor cost and the cold-cache kernel-construction time against the
  optimal-transport baseline, on graphs large enough for the difference between
  a per-graph descriptor and a per-pair transport solve to matter.

Writes ``results/processed/seeds_scale_properties.json``.
"""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from seeds.data import AttrGraph, load_dataset, node_features, REGISTRY  # noqa: E402
from seeds.kernels import seeds_kernel  # noqa: E402
from seeds.seeds import SeedsConfig, build_seeds, node_entropy_profiles  # noqa: E402

#: (dataset, version).  REDDIT-BINARY is only reachable in the deduplicated
#: release; that is recorded here and in the manuscript rather than glossed over.
TARGETS = [("REDDIT-BINARY", "clean"), ("COLLAB", "original")]

#: Invariance and the cost comparison are measured on a sample rather than the
#: whole dataset: the transport baseline is quadratic in the number of graphs and
#: measuring it on 5000 graphs would cost more than the experiment is worth.
#:
#: The sample is drawn uniformly at random with a fixed seed, not taken as a
#: prefix.  TU-format files are ordered by class and, on COLLAB, by size: the
#: first 120 graphs average 59 vertices and 825 edges against 74 and 2457 for the
#: dataset, so a prefix understates the descriptor cost by an order of magnitude.
#: We found this by comparing a prefix estimate against an observed full run and
#: report it because a cost measured on an unrepresentative sample is worse than
#: no measurement at all.
SAMPLE_SEED = 0
N_INVARIANCE = 150
#: Sample used to time the descriptor stage.
N_DESCRIPTOR = 120
COST_SIZES = (50, 100, 200)


def permute(g: AttrGraph, f: np.ndarray, rng) -> tuple[AttrGraph, np.ndarray]:
    p = rng.permutation(g.n)
    inv = np.argsort(p)
    if g.m:
        e = np.sort(np.stack([inv[g.edges[:, 0]], inv[g.edges[:, 1]]], 1), axis=1)
        o = np.lexsort((e[:, 1], e[:, 0]))
        e = e[o]
    else:
        e, o = np.zeros((0, 2), np.int64), np.zeros(0, int)
    g2 = AttrGraph(
        n=g.n, edges=e, y=g.y,
        node_labels=None if g.node_labels is None else g.node_labels[p],
        node_attrs=None if g.node_attrs is None else g.node_attrs[p],
        edge_labels=None if g.edge_labels is None else g.edge_labels[o],
    )
    return g2, f[p]


def wl_continuous(graphs, feats, depth: int = 2):
    embs = []
    for g, f in zip(graphs, feats):
        cur = f.copy()
        acc = [cur]
        for _ in range(depth):
            nxt = np.empty_like(cur)
            for v in range(g.n):
                nb = g.neighbours[v]
                nxt[v] = 0.5 * (cur[v] + (cur[nb].mean(axis=0) if nb.size else cur[v]))
            cur = nxt
            acc.append(cur)
        embs.append(np.hstack(acc))
    return embs


def main() -> int:
    out: dict = {}
    for ds, ver in TARGETS:
        print(f"=== {ds}[{ver}] ===", flush=True)
        graphs, _ = load_dataset(ds, ver)
        feats = node_features(graphs, REGISTRY[ds])
        rec: dict = {"version": ver, "n_graphs": len(graphs),
                     "mean_nodes": float(np.mean([g.n for g in graphs])),
                     "mean_edges": float(np.mean([g.m for g in graphs]))}

        # --- draw the samples uniformly at random, fixed seed ---------------
        srng = np.random.default_rng(SAMPLE_SEED)
        order = srng.permutation(len(graphs))
        pick = lambda k: [int(i) for i in order[:min(k, len(graphs))]]  # noqa: E731

        # --- how often does the back-off fire? -----------------------------
        cfg = SeedsConfig()
        inv_idx = pick(N_INVARIANCE)
        sample = [graphs[i] for i in inv_idx]
        sample_feats = [feats[i] for i in inv_idx]
        effs = np.stack([e for g in sample
                         for e in node_entropy_profiles(g, cfg)[1]])
        nominal = np.array(cfg.radii)
        fired = (effs < nominal[None, :])
        rec["backoff"] = {
            "n_vertices": int(effs.shape[0]),
            "radii": list(cfg.radii),
            "fraction_backed_off_per_radius":
                [float(x) for x in fired.mean(axis=0)],
            "fraction_any_backoff": float(fired.any(axis=1).mean()),
            "effective_radius_counts":
                {int(k): int(v) for k, v in zip(*np.unique(effs, return_counts=True))},
        }
        print(f"  back-off fires on {100 * rec['backoff']['fraction_any_backoff']:.1f}%"
              f" of {rec['backoff']['n_vertices']} vertices", flush=True)

        # --- invariance, with the back-off active --------------------------
        rng = np.random.default_rng(0)
        perm = [permute(g, f, rng) for g, f in zip(sample, sample_feats)]
        tr = np.arange(len(sample) // 2)
        B = build_seeds(sample, sample_feats, cfg)
        Bp = build_seeds([p[0] for p in perm], [p[1] for p in perm], cfg)
        K, _ = seeds_kernel(B, tr, combine="sum", gamma="median")
        Kp, _ = seeds_kernel(Bp, tr, combine="sum", gamma="median")
        rel = float(np.linalg.norm(K - Kp) / max(np.linalg.norm(K), 1e-30))
        rec["invariance_relative_gram_change"] = rel
        print(f"  invariance: relative Gram change {rel:.2e}", flush=True)

        # --- PSD diagnostic -------------------------------------------------
        ev = np.linalg.eigvalsh(0.5 * (K + K.T))
        rec["min_eigenvalue"] = float(ev.min())

        # --- descriptor cost, on a bounded sample ---------------------------
        # Timed on a fixed prefix rather than the whole dataset: building the
        # full COLLAB descriptor did not complete in over four hours on this
        # machine, which is itself reported as a limitation.  The sample size is
        # fixed in advance and the same for both datasets.
        d_idx = pick(N_DESCRIPTOR)
        smp, smpf = [graphs[i] for i in d_idx], [feats[i] for i in d_idx]
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        t0 = time.perf_counter()
        Ball = build_seeds(smp, smpf, cfg)
        dt = time.perf_counter() - t0
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        rec["descriptor"] = {
            "n_graphs_timed": len(smp),
            "mean_nodes_timed": float(np.mean([g.n for g in smp])),
            "mean_edges_timed": float(np.mean([g.m for g in smp])),
            "seconds_total": dt,
            "ms_per_graph": 1000 * dt / len(smp),
            "feature_dim": int(sum(v.shape[1] for v in Ball.values())),
            "descriptor_mb": sum(v.nbytes for v in Ball.values()) / 2 ** 20,
            "estimated_full_dataset_minutes": dt / len(smp) * len(graphs) / 60.0,
            "peak_rss_mb": peak,
            "peak_rss_increase_mb": max(0.0, peak - before),
        }
        print(f"  descriptor {rec['descriptor']['ms_per_graph']:.0f} ms/graph, "
              f"{dt:.0f}s total, peak {peak:.0f} MB", flush=True)
        del Ball

        # --- cold-cache kernel construction versus optimal transport --------
        import ot as pot
        rows = []
        for n in COST_SIZES:
            c_idx = pick(n)
            g, f = [graphs[i] for i in c_idx], [feats[i] for i in c_idx]
            trn = np.arange(n // 2)
            t0 = time.perf_counter()
            Bn = build_seeds(g, f, cfg)
            seeds_kernel(Bn, trn, combine="sum", gamma="median")
            t_seeds = time.perf_counter() - t0

            t0 = time.perf_counter()
            embs = wl_continuous(g, f)
            D = np.zeros((n, n))
            for i in range(n):
                a = np.ones(embs[i].shape[0]) / embs[i].shape[0]
                for j in range(i + 1, n):
                    b = np.ones(embs[j].shape[0]) / embs[j].shape[0]
                    M = pot.dist(embs[i], embs[j], metric="euclidean")
                    D[i, j] = D[j, i] = pot.emd2(a, b, M)
            lam = 1.0 / max(np.median(D[np.triu_indices(n, 1)]), 1e-12)
            np.exp(-lam * D)
            t_wwl = time.perf_counter() - t0

            rows.append({"n_graphs": n, "seeds_seconds": t_seeds,
                         "wwl_seconds": t_wwl,
                         "ratio": t_wwl / max(t_seeds, 1e-12)})
            print(f"  n={n:4d}  SEEDS {t_seeds:7.2f}s   WWL {t_wwl:9.2f}s"
                  f"   x{rows[-1]['ratio']:.1f}", flush=True)
        rec["cost_comparison"] = rows
        out[ds] = rec

    p = ROOT / "results" / "processed" / "seeds_scale_properties.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
