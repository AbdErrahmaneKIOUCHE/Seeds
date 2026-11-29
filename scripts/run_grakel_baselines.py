"""Compute classical graph-kernel Gram matrices with GraKeL.

Executed with the interpreter of the separate GraKeL virtualenv (``.venv-grakel``,
or ``$GRAKEL_PYTHON``; see :func:`seeds.utils.grakel_python`),
because the GraKeL wheel is compiled against NumPy 1.x while the main
environment runs NumPy 2.x.  The script reads a small ``.npz`` bundle describing
the dataset (written by ``scripts/export_for_grakel.py``) and writes one ``.npy``
Gram matrix plus a ``.json`` sidecar with the wall-clock time per kernel.

Declared protocol deviation
---------------------------
Each Gram matrix is computed **once over all graphs** rather than refitted inside
every training fold.  For WL-style kernels this makes the colour vocabulary
transductive.  This is the protocol used by essentially the whole graph-kernel
literature (including the HEADS paper), it uses no label information, and it can
only *help* the baselines, so the comparison stays conservative with respect to
our own leak-free methods (``tests/test_no_leakage.py`` checks that the WL
vocabulary can be restricted to the training graphs).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import scipy.sparse as sp

try:
    from grakel import Graph
    from grakel.kernels import (
        GraphletSampling,
        NeighborhoodHash,
        NeighborhoodSubgraphPairwiseDistance,
        PropagationAttr,
        ShortestPath,
        VertexHistogram,
        WeisfeilerLehman,
        WeisfeilerLehmanOptimalAssignment,
    )
except Exception as exc:  # pragma: no cover
    print(f"GraKeL unavailable: {exc}", file=sys.stderr)
    raise SystemExit(2)


def build_graphs(bundle: dict, with_attrs: bool) -> list:
    """Build GraKeL graphs from the exported bundle.

    A *sparse* adjacency matrix is used rather than an adjacency dictionary so that
    isolated vertices are represented (several GraKeL kernels raise
    ``vertex not inside edge dictionary`` otherwise, which affects every dataset
    containing disconnected graphs), and rather than a dense one because a dense
    n-by-n array costs 264 MB for a single 5748-node graph and exhausts memory on
    DD.  A constant edge label is attached because NSPD requires edge labels; a
    constant label leaves the kernel unchanged relative to the unlabelled case.
    """
    n_graphs = int(bundle["n_graphs"])
    graphs = []
    for gi in range(n_graphs):
        edges = np.asarray(bundle[f"edges_{gi}"]).reshape(-1, 2)
        n = int(bundle[f"n_{gi}"])
        labels = bundle[f"labels_{gi}"]
        if edges.size:
            r = np.concatenate([edges[:, 0], edges[:, 1]])
            c = np.concatenate([edges[:, 1], edges[:, 0]])
            data = np.ones(r.size, dtype=np.float64)
        else:
            r = c = np.zeros(0, dtype=np.int64)
            data = np.zeros(0, dtype=np.float64)
        adj = sp.coo_matrix((data, (r, c)), shape=(n, n)).tocsr()
        nl = ({i: attr_key(bundle[f"attrs_{gi}"][i]) for i in range(n)}
              if with_attrs else {i: int(labels[i]) for i in range(n)})
        el = {}
        for u, v in edges:
            el[(int(u), int(v))] = 1
            el[(int(v), int(u))] = 1
        graphs.append(Graph(adj, node_labels=nl, edge_labels=el))
    return graphs


def attr_key(vec):
    return tuple(float(x) for x in np.asarray(vec).ravel())


KERNELS = {
    "WL-1": lambda: WeisfeilerLehman(n_iter=1, base_graph_kernel=VertexHistogram, normalize=True),
    "WL-2": lambda: WeisfeilerLehman(n_iter=2, base_graph_kernel=VertexHistogram, normalize=True),
    "WL-3": lambda: WeisfeilerLehman(n_iter=3, base_graph_kernel=VertexHistogram, normalize=True),
    "WL-5": lambda: WeisfeilerLehman(n_iter=5, base_graph_kernel=VertexHistogram, normalize=True),
    "WL-OA-3": lambda: WeisfeilerLehmanOptimalAssignment(n_iter=3, normalize=True),
    "SP": lambda: ShortestPath(normalize=True, with_labels=True),
    "GS": lambda: GraphletSampling(normalize=True, sampling={"n_samples": 500}),
    "NH": lambda: NeighborhoodHash(normalize=True),
    "NSPD": lambda: NeighborhoodSubgraphPairwiseDistance(normalize=True, r=3, d=4),
    "VH": lambda: VertexHistogram(normalize=True),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kernels", nargs="*", default=list(KERNELS))
    ap.add_argument("--timeout-seconds", type=float, default=3600.0)
    args = ap.parse_args()

    data = np.load(args.bundle, allow_pickle=True)
    bundle = {k: data[k] for k in data.files}
    graphs = build_graphs(bundle, with_attrs=False)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {}
    for name in args.kernels:
        if name not in KERNELS:
            continue
        target = out_dir / f"{name}.npy"
        if target.exists():
            print(f"[skip] {name}")
            continue
        t0 = time.perf_counter()
        try:
            k = KERNELS[name]().fit_transform(graphs)
            k = np.asarray(k, dtype=np.float64)
            k = 0.5 * (k + k.T)
            elapsed = time.perf_counter() - t0
            tmp = target.with_suffix(".tmp.npy")
            np.save(tmp, k)
            tmp.replace(target)
            report[name] = {"status": "ok", "seconds": elapsed, "shape": list(k.shape)}
            print(f"[ok  ] {name:10s} {elapsed:8.2f}s")
        except MemoryError:
            report[name] = {"status": "out_of_memory", "seconds": time.perf_counter() - t0}
            print(f"[OOM ] {name}")
        except Exception as exc:
            report[name] = {"status": "failed", "error": str(exc)[:300],
                            "traceback": traceback.format_exc()[-800:],
                            "seconds": time.perf_counter() - t0}
            print(f"[fail] {name}: {exc}")
    path = out_dir / "grakel_report.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(report)
    path.write_text(json.dumps(old, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
