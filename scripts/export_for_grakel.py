"""Export a dataset to a NumPy bundle readable by the isolated GraKeL venv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from seeds.data import REGISTRY, load_dataset, node_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--version", default="original")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    graphs, y = load_dataset(args.dataset, args.version)
    feats = node_features(graphs, REGISTRY[args.dataset])
    bundle: dict[str, np.ndarray] = {"n_graphs": np.array(len(graphs)), "y": y}
    for gi, (g, f) in enumerate(zip(graphs, feats)):
        bundle[f"edges_{gi}"] = g.edges
        bundle[f"n_{gi}"] = np.array(g.n)
        bundle[f"labels_{gi}"] = (
            g.node_labels if g.node_labels is not None else g.degrees
        )
        bundle[f"attrs_{gi}"] = f
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **bundle)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
