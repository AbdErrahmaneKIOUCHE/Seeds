"""Numerical checks of the propositions, and descriptor cost.

Produces ``results/processed/seeds_properties.json``:

* the relative Frobenius change of the Gram matrix under random relabelling,
  including a configuration whose budget forces the radius back-off on every
  graph -- the case where a size-capped construction loses invariance;
* the minimum eigenvalue over every Gram matrix built during the sweep;
* descriptor time per graph and the distribution of effective radii.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from seeds.data import AttrGraph, load_dataset, node_features, REGISTRY  # noqa: E402
from seeds.seeds import SeedsConfig, build_seeds, node_entropy_profiles  # noqa: E402
from seeds.kernels import seeds_kernel  # noqa: E402

DATASETS = ["MUTAG", "ENZYMES", "MSRC_21C"]
SUBSETS = [("entropy", "strata", "attrmean", "weighted", "size"),
           ("strata", "attrmean", "size"), ("attrmean", "size")]


def permute(g, f, rng):
    p = rng.permutation(g.n); inv = np.argsort(p)
    if g.m:
        e = np.sort(np.stack([inv[g.edges[:, 0]], inv[g.edges[:, 1]]], 1), axis=1)
        o = np.lexsort((e[:, 1], e[:, 0])); e = e[o]
    else:
        e, o = np.zeros((0, 2), np.int64), np.zeros(0, int)
    g2 = AttrGraph(n=g.n, edges=e, y=g.y,
                   node_labels=None if g.node_labels is None else g.node_labels[p],
                   node_attrs=None if g.node_attrs is None else g.node_attrs[p],
                   edge_labels=None if g.edge_labels is None else g.edge_labels[o])
    return g2, f[p]


def wl_continuous(graphs, feats, depth=2):
    """Continuous Weisfeiler--Lehman node embeddings, as used by WWL."""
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


def cost_comparison(ds="ENZYMES", sizes=(100, 200, 400)):
    """Cold-cache wall-clock to build one kernel matrix, SEEDS versus WWL.

    Both are timed on the same machine, in the same process, on the same graphs,
    from scratch: no cached descriptor or distance matrix is reused.  This is the
    measurement behind the cost claim; the accuracy comparison is separate.
    """
    import ot as pot

    g_all, _ = load_dataset(ds, "original")
    f_all = node_features(g_all, REGISTRY[ds])
    rows = []
    for n in sizes:
        if n > len(g_all):
            continue
        g, f = g_all[:n], f_all[:n]
        tr = np.arange(n // 2)

        t0 = time.perf_counter()
        B = build_seeds(g, f, SeedsConfig())
        K, _ = seeds_kernel(B, tr, combine="sum", gamma="median")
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
        _ = np.exp(-lam * D)
        t_wwl = time.perf_counter() - t0

        rows.append({"n_graphs": n, "seeds_seconds": t_seeds,
                     "wwl_seconds": t_wwl, "ratio": t_wwl / max(t_seeds, 1e-12)})
        print(f"  n={n:4d}  SEEDS {t_seeds:7.2f}s   WWL {t_wwl:8.2f}s"
              f"   x{t_wwl / max(t_seeds, 1e-12):.1f}")
    return {"dataset": ds, "rows": rows,
            "note": ("one kernel matrix from scratch, same process, same graphs; "
                     "SEEDS builds one descriptor per graph, WWL solves one exact "
                     "optimal-transport problem per graph pair")}


def main() -> int:
    out = {"invariance": {}, "psd": {}, "cost": {}}
    mins = []
    for ds in DATASETS:
        g, y = load_dataset(ds, "original")
        f = node_features(g, REGISTRY[ds])
        rng = np.random.default_rng(0)
        perm = [permute(a, b, rng) for a, b in zip(g, f)]
        tr = np.arange(len(g) // 2)
        for tag, cfg in [("default", SeedsConfig()),
                         ("tight_budget", SeedsConfig(radii=(1, 2, 3), max_region=4))]:
            t0 = time.perf_counter(); B = build_seeds(g, f, cfg); dt = time.perf_counter() - t0
            Bp = build_seeds([p[0] for p in perm], [p[1] for p in perm], cfg)
            K, _ = seeds_kernel(B, tr, combine="sum", gamma="median")
            Kp, _ = seeds_kernel(Bp, tr, combine="sum", gamma="median")
            rel = float(np.linalg.norm(K - Kp) / max(np.linalg.norm(K), 1e-30))
            out["invariance"].setdefault(ds, {})[tag] = rel
            if tag == "default":
                _, eff = node_entropy_profiles(g[0], cfg)
                effs = np.concatenate([node_entropy_profiles(x, cfg)[1].ravel()
                                       for x in g[:50]])
                out["cost"][ds] = {
                    "ms_per_graph": 1000 * dt / len(g),
                    "n_graphs": len(g),
                    "feature_dim": int(sum(v.shape[1] for v in B.values())),
                    "effective_radius_counts": {int(k): int(v) for k, v in
                        zip(*np.unique(effs, return_counts=True))},
                }
            for sub in SUBSETS:
                for comb in ("sum", "concat"):
                    KK, _ = seeds_kernel(B, tr, use_blocks=sub, combine=comb,
                                         gamma="median")
                    mins.append(float(np.linalg.eigvalsh(0.5 * (KK + KK.T)).min()))
    print("cost comparison (cold cache, one kernel matrix):")
    out["cost_comparison"] = cost_comparison()
    out["psd"] = {"n_gram_matrices": len(mins),
                  "min_eigenvalue_overall": min(mins),
                  "max_of_minimum_eigenvalues": max(mins)}
    p = ROOT / "results" / "processed" / "seeds_properties.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
