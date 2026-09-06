"""How fast can a single training step possibly be on this machine?

Answers one question and no other: is the GNN block limited by arithmetic or by
per-step overhead?  On TU-sized graphs -- a few tens of vertices -- a batch is a
matrix multiply that any modern GPU finishes in microseconds, while each step
still pays fixed costs: Python, autograd bookkeeping, and one CUDA kernel launch
per operation.  Below a few hundred microseconds per step those fixed costs are
the whole runtime and a faster GPU changes nothing.

Run:  python scripts/bench_gnn_step.py --dataset AIDS
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

from seeds.data import REGISTRY, load_dataset, node_features

sys.path.insert(0, str(ROOT / "scripts"))
from run_gnn_baselines import GNN  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="AIDS")
    ap.add_argument("--version", default="original")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=300)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev}"
          + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else ""))

    g, y = load_dataset(a.dataset, a.version)
    f = node_features(g, REGISTRY[a.dataset])
    data = []
    for gg, ff, yy in zip(g, f, y):
        e = (np.vstack([gg.edges, gg.edges[:, ::-1]]).T if gg.m
             else np.zeros((2, 0), dtype=np.int64))
        data.append(Data(x=torch.tensor(ff, dtype=torch.float),
                         edge_index=torch.tensor(e, dtype=torch.long),
                         y=torch.tensor([int(yy)], dtype=torch.long)))
    batch = Batch.from_data_list(data[:a.batch_size]).to(dev)
    n_cls = int(np.unique(y).size)

    print(f"{a.dataset}: batch of {a.batch_size} graphs = "
          f"{int(batch.num_nodes)} nodes, {int(batch.num_edges)} edges, "
          f"{f[0].shape[1]} features\n")

    for kind in ("GCN", "GIN", "SAGE", "GAT"):
        model = GNN(kind, f[0].shape[1], 64, n_cls, layers=3).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(20):                      # warm-up: CUDA context, cuDNN
            opt.zero_grad(); F.cross_entropy(model(batch), batch.y).backward(); opt.step()
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(a.steps):
            opt.zero_grad(); F.cross_entropy(model(batch), batch.y).backward(); opt.step()
        if dev == "cuda":
            torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - t0) / a.steps
        print(f"  {kind:5s} {ms:6.2f} ms/step"
              f"   -> {ms * 26 * 150 / 1000:6.1f}s per config (26 batches x 150 epochs)"
              f"   -> {ms * 26 * 150 * 18 / 1000 / 60:5.1f} min per fold (18 configs)")

    print("\nReading: below ~0.5 ms/step you are overhead-bound and the GPU is idle;")
    print("a bigger GPU would change nothing. The lever is the grid size, not the card.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
