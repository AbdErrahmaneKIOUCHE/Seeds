"""GNN baselines (GCN, GIN, GraphSAGE, GAT) on the *same* outer folds.

Fairness rules applied here:

* identical outer folds to every kernel method (``seeds.splits``);
* identical node features (``seeds.data.node_features`` under the declared policy);
* hyperparameters (hidden width, layers, learning rate) selected on an inner
  validation split carved out of the outer training block, never on the test set;
* early stopping on that same inner split;
* a fixed epoch budget, reported alongside the accuracy;
* the selection grid is *larger* than the one any single kernel receives, so a
  poor neural result here cannot be attributed to a thin search.

Two presets.  ``--preset quick`` is the reduced protocol used when only CPU is
available: fewer folds, one configuration, a short epoch budget.  ``--preset
fair`` matches the kernels fold-for-fold (3 repeats x 10 outer folds), searches
18 configurations and trains for up to 300 epochs with patience 50.  Whichever
is used is recorded verbatim in the result file, because the difference between
them is exactly the difference between a baseline one can quote and one that
merely occupies a row.

Runs on GPU when one is visible (``--device auto``).  Device choice affects
wall-clock only; the selected configuration and the reported accuracy come from
the same seeds and the same folds either way.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch_geometric.data import Batch, Data  # noqa: E402
from torch_geometric.nn import (  # noqa: E402
    GATConv, GCNConv, GINConv, SAGEConv, global_add_pool, global_mean_pool,
)

from seeds.data import REGISTRY, load_dataset, node_features  # noqa: E402
from seeds.evaluation import FoldResult, MethodResult  # noqa: E402
from seeds.splits import make_splits  # noqa: E402
from seeds.utils import atomic_write_json, environment_report, get_logger, set_seed  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402

LOG = get_logger("gnn")
RAW = ROOT / "results" / "raw"


class GNN(torch.nn.Module):
    """One architecture family, configurable depth/width, mean or sum readout."""

    def __init__(self, kind: str, in_dim: int, hidden: int, n_classes: int, layers: int = 3):
        super().__init__()
        self.kind = kind
        self.convs = torch.nn.ModuleList()
        d = in_dim
        for _ in range(layers):
            if kind == "GCN":
                self.convs.append(GCNConv(d, hidden))
            elif kind == "SAGE":
                self.convs.append(SAGEConv(d, hidden))
            elif kind == "GAT":
                self.convs.append(GATConv(d, hidden, heads=2, concat=False))
            elif kind == "GIN":
                mlp = torch.nn.Sequential(
                    torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden))
                self.convs.append(GINConv(mlp, train_eps=True))
            else:
                raise ValueError(kind)
            d = hidden
        self.lin1 = torch.nn.Linear(hidden, hidden)
        self.lin2 = torch.nn.Linear(hidden, n_classes)

    def forward(self, data):
        x, ei, batch = data.x, data.edge_index, data.batch
        for conv in self.convs:
            x = F.relu(conv(x, ei))
        x = global_add_pool(x, batch) if self.kind == "GIN" else global_mean_pool(x, batch)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=0.5, training=self.training)
        return self.lin2(x)


def to_pyg(graphs, feats, y):
    out = []
    for g, f, yy in zip(graphs, feats, y):
        if g.m:
            e = np.vstack([g.edges, g.edges[:, ::-1]]).T
        else:
            e = np.zeros((2, 0), dtype=np.int64)
        out.append(Data(x=torch.tensor(f, dtype=torch.float),
                        edge_index=torch.tensor(e, dtype=torch.long),
                        y=torch.tensor([int(yy)], dtype=torch.long)))
    return out


def inner_split(tr, labels, n_classes, seed):
    """Carve a validation block out of the training block.

    Two things have to be handled and neither is cosmetic.

    *Singleton classes.*  MSRC\_21C has 17 classes over 209 graphs and at least
    one class with a single member, so a stratified split is impossible: sklearn
    raises rather than silently dropping the class.  We fall back to an
    unstratified split and record that we did, because a validation block that
    does not contain a class cannot measure performance on it and the reader
    should know which datasets are in that situation.

    *Validation blocks too small to select on.*  A flat 10% of a small training
    block gives roughly two samples per class at 17 classes, and choosing among
    eighteen configurations on that is closer to sampling noise than to model
    selection.  We therefore ask for at least two samples per class, capped at
    30% so the training block stays usable.  On every dataset with few classes
    this floor is inactive and the split stays at the usual 10%.
    """
    n = len(tr)
    frac = min(0.3, max(0.1, (2 * n_classes) / max(n, 1)))
    counts = np.bincount(labels, minlength=n_classes)
    stratified = bool((counts[counts > 0] >= 2).all())
    try:
        a, b = train_test_split(tr, test_size=frac, random_state=seed,
                                stratify=labels if stratified else None)
    except ValueError:
        # Stratification can still fail when a class is too rare for the chosen
        # fraction; fall back rather than abort the dataset.
        stratified = False
        a, b = train_test_split(tr, test_size=frac, random_state=seed)
    return a, b, {"inner_val_fraction": frac, "inner_val_size": len(b),
                  "inner_val_stratified": stratified}


def collate_once(data, idx, batch_size, device, generator=None):
    """Collate a set of graphs into fixed mini-batches, once, on the device.

    These datasets have graphs of a few tens of vertices, so the arithmetic of a
    forward pass is negligible next to the cost of *assembling* a batch: PyG's
    collation is Python-level work (concatenating features, offsetting edge
    indices, building the batch vector) and it was being redone every epoch, for
    every one of the eighteen grid configurations, on the CPU.  Measured on the
    reference machine that overhead was the entire runtime; the GPU was idle.

    We therefore assemble the batches once per fold and keep them resident on the
    device.  The partition of graphs into batches is fixed by ``generator``; what
    varies across epochs is the *order* the batches are visited in, not their
    contents.  That is a mild departure from per-epoch reshuffling and it is
    applied identically to every architecture, every configuration and every
    fold, so it cannot advantage one method over another.  It is recorded in the
    result file.
    """
    perm = torch.randperm(len(idx), generator=generator).tolist()
    order = [idx[i] for i in perm]
    return [Batch.from_data_list([data[i] for i in order[s:s + batch_size]]).to(device)
            for s in range(0, len(order), batch_size)]


def prepare_fold(data, tr, te, n_classes, seed, batch_size, device):
    """Everything a fold needs, built once and shared by all grid configurations."""
    g = torch.Generator().manual_seed(seed)
    tr_in, tr_val, split_info = inner_split(
        tr, np.array([int(data[i].y) for i in tr]), n_classes, seed)
    return {
        "train": collate_once(data, list(tr_in), batch_size, device, g),
        "val": collate_once(data, list(tr_val), 256, device, g),
        "test": collate_once(data, list(te), 256, device, g),
        "info": split_info,
    }


def train_eval(kind, fold_data, n_classes, in_dim, hidden, lr, epochs, seed,
               patience=30, layers=3, device="cpu"):
    torch.manual_seed(seed)
    split_info = fold_data["info"]
    model = GNN(kind, in_dim, hidden, n_classes, layers=layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    loader = fold_data["train"]
    val_loader = fold_data["val"]
    order = torch.Generator().manual_seed(seed)
    best_val, best_state, bad = -1.0, None, 0
    if device == "cuda":
        torch.cuda.synchronize()      # CUDA is async; time the work, not the queue
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for k in torch.randperm(len(loader), generator=order).tolist():
            batch = loader[k]
            opt.zero_grad()
            loss = F.cross_entropy(model(batch), batch.y)
            loss.backward()
            opt.step()
        model.eval()
        correct = tot = 0
        with torch.no_grad():
            for batch in val_loader:
                correct += int((model(batch).argmax(1) == batch.y).sum())
                tot += int(batch.y.size(0))
        acc = correct / max(tot, 1)
        if acc > best_val:
            best_val, bad = acc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if device == "cuda":
        torch.cuda.synchronize()
    fit_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    t1 = time.perf_counter()
    preds, scores, ys = [], [], []
    with torch.no_grad():
        for batch in fold_data["test"]:
            logits = model(batch)
            preds.append(logits.argmax(1).cpu().numpy())
            scores.append(torch.softmax(logits, 1).cpu().numpy())
            ys.append(batch.y.cpu().numpy())
    if device == "cuda":
        torch.cuda.synchronize()
    pred_s = time.perf_counter() - t1
    return (np.concatenate(preds), np.concatenate(scores), np.concatenate(ys),
            best_val, fit_s, pred_s, split_info)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--version", default="original")
    ap.add_argument("--models", nargs="*", default=["GCN", "GIN", "SAGE", "GAT"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-repeats", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--single-config", action="store_true",
                    help="use one (hidden, lr) setting instead of the 2-point grid")
    ap.add_argument("--preset", choices=["quick", "fair"], default=None,
                    help="quick: the reduced CPU protocol. fair: same folds as the "
                         "kernels, 18-point grid, 300 epochs, patience 50.")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=0,
                    help="torch CPU threads; 0 = leave torch's default")
    ap.add_argument("--max-folds", type=int, default=None,
                    help="evaluate only the first N outer folds (recorded in the result)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    set_seed(20250817)
    if args.preset == "fair":
        # Fold-for-fold identical to the kernels, and a wider search than any
        # single kernel receives.  Anything less and a weak neural row is not
        # evidence about the method.
        args.max_repeats = max(args.max_repeats, args.repeats)
        args.max_folds = None
        args.epochs = max(args.epochs, 300)
        args.patience = max(args.patience, 50)
        args.single_config = False
    elif args.preset == "quick":
        args.single_config = True

    if args.threads:
        torch.set_num_threads(args.threads)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    LOG.info("device=%s%s", device,
             f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else "")
    ds, ver = args.dataset, args.version
    graphs, y = load_dataset(ds, ver)
    feats = node_features(graphs, REGISTRY[ds])
    data = to_pyg(graphs, feats, y)
    plan = make_splits(y, ds, ver, repeats=args.repeats)
    n_classes = int(np.unique(y).size)
    in_dim = feats[0].shape[1]

    # (hidden, lr) grid, selected on the inner validation split.  Reduced to a
    # single setting under the 2-core compute budget; the reduction is recorded in
    # the result file (see budget_for() in scripts/run_experiments.py).
    if args.single_config:
        grid = [(64, 1e-3, 3)]
    elif args.preset == "fair":
        grid = [(h, lr, L) for h in (32, 64, 128)
                for lr in (1e-2, 1e-3, 5e-4) for L in (2, 3)]
    else:
        grid = [(32, 1e-2, 3), (64, 1e-3, 3)]
    LOG.info("grid: %d configurations", len(grid))

    for kind in args.models:
        out = RAW / f"{ds}__{ver}__GNN-{kind}.json"
        if out.exists() and not args.force:
            LOG.info("skip GNN-%s", kind)
            continue
        res = MethodResult(f"GNN-{kind}", ds, ver)
        for rep, fold, tr, te in plan.iter_outer():
            if rep >= args.max_repeats:
                continue
            if args.max_folds is not None and fold >= args.max_folds:
                continue
            # Built once and shared by every configuration in the grid: this is
            # the change that moved the bottleneck off the CPU.
            seed = plan.seeds[rep] + fold
            t_fold = time.perf_counter()
            fold_data = prepare_fold(data, tr, te, n_classes, seed,
                                     args.batch_size, device)
            best = (-1.0, None)
            for hidden, lr, layers in grid:
                pred, sc, yt, val, fs, ps, si = train_eval(
                    kind, fold_data, n_classes, in_dim, hidden, lr,
                    args.epochs, seed=seed, patience=args.patience,
                    layers=layers, device=device)
                if val > best[0]:
                    best = (val, (pred, sc, yt, hidden, lr, layers, fs, ps, si))
            pred, sc, yt, hidden, lr, layers, fs, ps, si = best[1]
            fold_seconds = time.perf_counter() - t_fold
            del fold_data
            if device == "cuda":
                torch.cuda.empty_cache()
            auc = None
            if n_classes == 2 and len(np.unique(yt)) == 2:
                try:
                    auc = float(roc_auc_score(yt, sc[:, 1]))
                except Exception:
                    auc = None
            res.folds.append(FoldResult(
                repeat=rep, fold=fold,
                accuracy=float(accuracy_score(yt, pred)),
                balanced_accuracy=float(balanced_accuracy_score(yt, pred)),
                macro_f1=float(f1_score(yt, pred, average="macro", zero_division=0)),
                roc_auc=auc,
                chosen={"hidden": hidden, "lr": lr, "layers": layers,
                        "epochs_budget": args.epochs, "inner_val_acc": best[0],
                        **si},
                fit_seconds=fs, predict_seconds=ps,
                n_train=int(tr.size), n_test=int(te.size)))
            LOG.info("%s %s rep%d fold%d acc=%.3f  [fold %.0fs total, "
                     "%d configs, best config %.1fs]", ds, kind, rep, fold,
                     res.folds[-1].accuracy, fold_seconds, len(grid), fs)
        matched = (args.max_repeats >= args.repeats and args.max_folds is None)
        res.info = {"protocol_note": (
            f"{'protocol matched to the kernels' if matched else 'REDUCED protocol'}: "
            f"{args.max_repeats} repeat(s) x "
            f"{args.max_folds or plan.n_outer} of {plan.n_outer} outer folds "
            f"(kernels use {args.repeats} repeats x {plan.n_outer} folds); "
            f"device {device}; epoch budget {args.epochs}, patience {args.patience}, "
            f"{len(grid)}-point (hidden, lr, layers) grid, batch size "
            f"{args.batch_size}; model selection and early stopping on a 10% inner "
            f"validation split carved from the training block"),
            "protocol_matched_to_kernels": bool(matched),
            "inner_val_stratified": bool(res.folds[0].chosen.get(
                "inner_val_stratified", True)) if res.folds else None,
            "grid_size": len(grid), "device": device,
            "batching": ("mini-batches collated once per fold and kept resident on "
                         "the device; the partition into batches is fixed by the "
                         "fold seed and the visiting order is reshuffled every "
                         "epoch"),
            "epochs": args.epochs, "patience": args.patience}
        atomic_write_json(out, {
            "summary": res.summary(), "folds": [f.__dict__ for f in res.folds],
            "psd": {}, "info": res.info, "extra": {},
            "environment": environment_report()})
        LOG.info("SAVED GNN-%s %s acc=%.4f", kind, ds, res.summary()["accuracy_mean"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
