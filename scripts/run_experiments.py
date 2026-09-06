"""Main benchmark driver: SEEDS, HEADS and every baseline on shared folds.

Usage examples::

    python scripts/run_experiments.py --dataset MUTAG --methods seeds WL-3
    python scripts/run_experiments.py --dataset ENZYMES --methods all --repeats 3

Every (method, dataset, version) result is written atomically to
``results/raw/<dataset>__<version>__<method>.json`` and is skipped on re-runs, so
the benchmark is resumable.
"""

from __future__ import annotations

import argparse
import os
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seeds.parallel import profiles_parallel, wwl_distances  # noqa: E402
from seeds.seeds import (SeedsConfig, build_seeds, profile_key,  # noqa: E402
                        seeds_profiles)
from seeds.cache import cached  # noqa: E402
from seeds.data import REGISTRY, load_dataset, node_features  # noqa: E402
from seeds.evaluation import DEFAULT_C_GRID, MethodResult, nested_cv  # noqa: E402
from seeds.heads import HeadsParams, heads_embeddings, heads_node_scores  # noqa: E402
from seeds.kernels import (  # noqa: E402
    degree_histogram_features,
    features_to_kernel,
    heads_kernel,
    label_histogram_features,
    seeds_kernel,
    size_features,
)
from seeds.psd import psd_report  # noqa: E402
from seeds.splits import make_splits  # noqa: E402
from seeds.utils import (atomic_write_json, environment_report, get_logger,
                        set_seed, stable_hash)  # noqa: E402

LOG = get_logger("run")
RAW = ROOT / "results" / "raw"
GRAKEL_PY = "/opt/grakel-env/bin/python"

GRAKEL_KERNELS = ["WL-1", "WL-2", "WL-3", "WL-5", "WL-OA-3", "SP", "GS", "NH", "NSPD", "VH"]

# --------------------------------------------------------------------------- #
# pre-registered search spaces (frozen before any test result was inspected)
# --------------------------------------------------------------------------- #
HEADS_GRID = {
    "T": [5, 10, 20],
    "r": [3, "full"],
    "M": [5, 10, 20],
    "gamma": [0.01, "median"],
    "convention": ["inv_sq", "scale"],
}
SW_GRID = {"n_proj": [64], "n_quantiles": [32], "gamma": ["median"]}
SIM_GRID = {"eps": [0.05, 0.1], "gamma": ["median"]}


#: SEEDS search space, frozen before any SEEDS accuracy was inspected on a test
#: fold.  Deliberately the same size as the HEADS grid so that the proposed
#: method and the method it extends receive the same amount of model selection.
SEEDS_GRID = {
    "radii": [(1, 2), (1, 2, 3)],
    "n_strata": [3, 5],
    "combine": ["sum", "concat"],
}

#: The block library is part of the method, and so is the choice of which blocks
#: to use: SEEDS offers a ladder of nested subsets to the *inner* cross-validation
#: loop, which never sees a test fold.  The ladder is deliberately short -- six
#: subsets rather than all thirty-one -- so that selection variance stays small.
SEEDS_SUBSETS = [
    ("entropy", "strata", "attrmean", "weighted", "size"),
    ("entropy", "strata", "attrmean", "size"),
    ("strata", "attrmean", "size"),
    ("entropy", "attrmean", "size"),
    ("attrmean", "size"),
    ("entropy", "weighted", "size"),
]

#: One-factor-at-a-time sensitivity sweep.  This is a *diagnostic*: every entry
#: is a single fixed configuration evaluated on the same outer folds, with no
#: inner-CV selection over configurations, so that the effect of one factor is
#: not confounded with the selection.  The operating point reported in the main
#: table is the one the inner loop selects; nothing in this sweep is used to
#: choose it, and the sweep is run after the main results are frozen.
SEEDS_SENS_REFERENCE = dict(radii=(1, 2), n_strata=4, max_region=60,
                            channels=("vn", "renyi2", "deg"))

def _seeds_sens_grid() -> dict:
    grid = {}
    for r in [(1,), (1, 2), (1, 2, 3), (1, 2, 3, 4)]:
        grid[f"seeds_sens_radii{len(r)}"] = dict(radii=r)
    for q in [2, 3, 4, 5, 6, 8]:
        grid[f"seeds_sens_Q{q}"] = dict(n_strata=q)
    for k in [20, 40, 60, 100]:
        grid[f"seeds_sens_kappa{k}"] = dict(max_region=k)
    for ch in [("vn",), ("renyi2",), ("deg",), ("vn", "renyi2"),
               ("vn", "renyi2", "deg")]:
        grid["seeds_sens_ch_" + "+".join(c[:3] for c in ch)] = dict(channels=ch)
    return grid

SEEDS_SENS = _seeds_sens_grid()


# --------------------------------------------------------------------------- #
# compute-budget rule (documented in configs/compute_budget.yaml)
# --------------------------------------------------------------------------- #
#: Above this many graphs the inner-CV cost of an SVM on a dense precomputed
#: kernel dominates.  The reduction is applied *identically to every method* on a
#: given dataset, is a function of dataset size only, and is recorded in the
#: result file -- it never depends on any observed score.
LARGE_DATASET_THRESHOLD = 1000
#: Second tier, for the social datasets used in the scalability study.  An SVM on
#: a dense precomputed kernel is at least quadratic in the number of graphs, so at
#: several thousand graphs the inner loop has to be trimmed further.  Like the
#: first tier this is a function of dataset size alone, is applied identically to
#: every method on a given dataset, and is recorded in the result file.
VERY_LARGE_DATASET_THRESHOLD = 3000
#: The descriptor cost is driven by the number of *vertices*, not the number of
#: graphs: it is one eigendecomposition per vertex and radius for the von Neumann
#: channel.  Above this many vertices in total we evaluate a single radius set
#: instead of two.  Like every other reduction here this is a function of the
#: dataset's size alone, is fixed before any accuracy on these datasets was seen,
#: and is recorded in the result file.
MANY_VERTICES_THRESHOLD = 200_000
#: Pair-count ceiling above which the exact-transport baseline is recorded as not
#: run rather than attempted.  Both large datasets exceed it: REDDIT-BINARY needs
#: two million exact transport solves on point clouds of several hundred vertices
#: and COLLAB twelve million.  The ceiling is a property of the baseline's cost,
#: fixed before any accuracy on those datasets was seen, and the cost itself is
#: measured directly on prefixes rather than guessed (Section "Behaviour at
#: Scale").  The seven main benchmarks are all far below it, so no number in the
#: main comparison is affected.
WWL_MAX_PAIRS = int(os.environ.get("SEEDS_WWL_MAX_PAIRS", os.environ.get("AMET_WWL_MAX_PAIRS", 1_000_000)))
#: Physical memory of the machine every run in this study was executed on.
#: Recorded with each baseline status so that an out-of-memory result is read as
#: a statement about this budget and this implementation, not about the method.
MEMORY_BUDGET_GB = float(os.environ.get("SEEDS_MEMORY_GB", os.environ.get("AMET_MEMORY_GB", 7)))


def budget_for(n_graphs: int, n_vertices: int | None = None) -> dict:
    """Grid/repeat reduction as a pure function of dataset size."""
    if n_graphs <= LARGE_DATASET_THRESHOLD:
        return _apply_vertex_rule(
            {"max_repeats": None, "c_grid": DEFAULT_C_GRID,
             "heads_r": HEADS_GRID["r"], "reduced": False}, n_vertices)
    if n_graphs > VERY_LARGE_DATASET_THRESHOLD:
        return _apply_vertex_rule({"max_repeats": 1, "c_grid": (1e-2, 1.0, 100.0),
                "heads_r": [3], "seeds_subsets": 2,
                "reason": (f"dataset has more than {VERY_LARGE_DATASET_THRESHOLD} "
                           "graphs; outer repeats reduced to 1 and the grid trimmed "
                           "to three regularisation values and two block subsets so "
                           "that the dense-kernel inner loop fits the compute "
                           f"budget of this machine ({os.cpu_count()} cores, "
                           f"{MEMORY_BUDGET_GB:g} GB declared)")}, n_vertices)
    return _apply_vertex_rule({"max_repeats": 1, "c_grid": (1e-2, 1e-1, 1.0, 10.0, 100.0),
            "heads_r": [3],
            # The block ladder is trimmed to its endpoints on large datasets so
            # that the number of simultaneously held Gram matrices stays within
            # the memory budget.  Like every other reduction here this is a
            # function of dataset size alone, is applied identically to every
            # method, and is recorded in the result file.
            "seeds_subsets": 3,
            "reason": (f"dataset has more than {LARGE_DATASET_THRESHOLD} graphs; "
                       "outer repeats reduced to 1 and the grid trimmed so that the "
                       f"run fits the compute budget of this machine "
                       f"({os.cpu_count()} cores, {MEMORY_BUDGET_GB:g} GB "
                       "declared)")}, n_vertices)


def _apply_vertex_rule(budget: dict, n_vertices: int | None) -> dict:
    if n_vertices is not None and n_vertices > MANY_VERTICES_THRESHOLD:
        budget = dict(budget)
        budget["seeds_radii"] = [(1, 2)]
        budget["n_vertices"] = int(n_vertices)
        budget["reason"] = (budget.get("reason", "") +
                            f" dataset has more than {MANY_VERTICES_THRESHOLD} "
                            "vertices in total; the SEEDS radius grid is reduced "
                            "to a single set because the descriptor cost is per "
                            "vertex.").strip()
        budget["reduced"] = True
    return budget


def result_path(dataset: str, version: str, method: str) -> Path:
    return RAW / f"{dataset}__{version}__{method}.json"


def save_result(res: MethodResult, extra: dict | None = None) -> None:
    payload = {
        "summary": res.summary(),
        "folds": [asdict(f) for f in res.folds],
        "psd": res.psd,
        "info": res.info,
        "extra": extra or {},
        "environment": environment_report(),
    }
    payload["extra"].setdefault("compute_budget", getattr(save_result, "_budget", {}))
    atomic_write_json(result_path(res.dataset, res.version, res.method), payload)
    s = res.summary()
    LOG.info("SAVED %-16s %-14s acc=%.4f +- %.4f  (%d folds, kernel %.1fs)",
             res.method, res.dataset, s["accuracy_mean"], s["accuracy_std"],
             s["n_folds"], s["kernel_seconds"])


# --------------------------------------------------------------------------- #
# descriptor caches
# --------------------------------------------------------------------------- #
def data_fingerprint(graphs, feats) -> str:
    """Content hash of the loaded graphs and their node features.

    Descriptor caches are keyed by ``(dataset, version, config)``.  For the
    benchmark archives that is sufficient: they are downloaded once against a
    published checksum and never change.  The synthetic diagnostics are
    different -- they are *generated*, so the same name can denote different
    data after a change to the generator.  For those we mix a content hash into
    the key, which makes a stale descriptor impossible rather than merely
    unlikely.  Benchmark keys are left untouched so that months of cached
    descriptors are not invalidated by this safeguard.
    """
    parts = [str(len(graphs))]
    for g, f in zip(graphs, feats):
        parts.append(f"{g.n}:{g.m}:{int(g.edges.sum()) if g.m else 0}")
        a = np.asarray(f)
        parts.append(f"{a.shape}:{float(a.sum()):.10g}")
    return stable_hash({"content": "|".join(parts)})


def cache_data_key(version: str, graphs, feats) -> dict:
    """``{}`` for immutable archives, a content hash for generated datasets."""
    if version != "synthetic":
        return {}
    return {"data": data_fingerprint(graphs, feats)}


def get_heads_scores(dataset, version, graphs, feats, T, r, sampler="diversity_snowball",
                     entropy="heads"):
    key = dict(kind="heads_scores", dataset=dataset, version=version, T=T, r=r,
               sampler=sampler, entropy=entropy)
    p = HeadsParams(T=T, r=(None if r == "full" else int(r)), sampler=sampler, entropy=entropy)

    def compute():
        t0 = time.perf_counter()
        out = [heads_node_scores(g, f, p) for g, f in zip(graphs, feats)]
        LOG.info("heads scores %s T=%s r=%s: %.1fs", dataset, T, r, time.perf_counter() - t0)
        return out

    return cached("heads_scores", key, compute)






# --------------------------------------------------------------------------- #
# method runners
# --------------------------------------------------------------------------- #
def run_majority(dataset, version, y, plan, max_repeats):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    from seeds.evaluation import FoldResult

    res = MethodResult("majority", dataset, version)
    for rep, fold, tr, te in plan.iter_outer():
        if max_repeats is not None and rep >= max_repeats:
            continue
        maj = int(np.bincount(y[tr]).argmax())
        pred = np.full(te.size, maj)
        res.folds.append(FoldResult(
            repeat=rep, fold=fold,
            accuracy=float(accuracy_score(y[te], pred)),
            balanced_accuracy=float(balanced_accuracy_score(y[te], pred)),
            macro_f1=float(f1_score(y[te], pred, average="macro", zero_division=0)),
            roc_auc=None, chosen={"config": "majority"}, fit_seconds=0.0,
            predict_seconds=0.0, n_train=int(tr.size), n_test=int(te.size)))
    return res


def run_feature_baseline(name, x, dataset, version, y, plan, max_repeats, budget=None):
    budget = budget or budget_for(x.shape[0])
    builders = {
        f"{name}-rbf": lambda tr, x=x: features_to_kernel(x, tr, "rbf", "median"),
        f"{name}-lin": lambda tr, x=x: features_to_kernel(x, tr, "linear"),
    }
    return nested_cv(name, dataset, version, y, plan, builders,
                     c_grid=budget["c_grid"], max_repeats=max_repeats)


def run_precomputed(name, k, dataset, version, y, plan, max_repeats, budget=None):
    budget = budget or budget_for(k.shape[0])
    builders = {name: lambda tr, k=k: (k, {})}
    return nested_cv(name, dataset, version, y, plan, builders,
                     c_grid=budget["c_grid"], max_repeats=max_repeats)


def run_heads(dataset, version, graphs, feats, y, plan, max_repeats, tag="heads",
              budget=None):
    """HEADS with its full published hyperparameter grid, selected in inner CV."""
    budget = budget or budget_for(len(graphs), sum(g.n for g in graphs))
    phis: dict[str, np.ndarray] = {}
    for T in HEADS_GRID["T"]:
        for r in budget["heads_r"]:
            scores = get_heads_scores(dataset, version, graphs, feats, T, r)
            for M in HEADS_GRID["M"]:
                p = HeadsParams(T=T, r=(None if r == "full" else int(r)), M=M)
                phis[f"T{T}_r{r}_M{M}"] = heads_embeddings(graphs, feats, p, scores=scores)
    builders = {}
    for label, phi in phis.items():
        for g in HEADS_GRID["gamma"]:
            for conv in HEADS_GRID["convention"]:
                builders[f"{label}_g{g}_{conv}"] = (
                    lambda tr, phi=phi, g=g, conv=conv: heads_kernel(
                        graphs, feats, HeadsParams(gamma=g, gamma_convention=conv),
                        tr, phi=phi)
                )
    return nested_cv(tag, dataset, version, y, plan, builders,
                     c_grid=budget["c_grid"], max_repeats=max_repeats)


def run_heads_paper_defaults(dataset, version, graphs, feats, y, plan, max_repeats,
                             convention="inv_sq"):
    """HEADS with exactly the paper's Table-2 hyperparameters and no tuning at all
    (``T=10, r=3, M=10, gamma=0.01, C=1e-3``), under one bandwidth convention."""
    scores = get_heads_scores(dataset, version, graphs, feats, 10, 3)
    phi = heads_embeddings(graphs, feats, HeadsParams(T=10, r=3, M=10), scores=scores)
    builders = {"paper-defaults": lambda tr: heads_kernel(
        graphs, feats, HeadsParams(gamma=0.01, gamma_convention=convention), tr, phi=phi)}
    tag = "heads_paper" if convention == "inv_sq" else "heads_paper_scaleconv"
    return nested_cv(tag, dataset, version, y, plan, builders,
                     c_grid=(1e-3,), max_repeats=max_repeats)


def run_heads_constant_weights(dataset, version, graphs, feats, y, plan, max_repeats):
    """Ablation: replace every entropy weight by the dataset mean."""
    builders = {}
    for T in [10]:
        scores = get_heads_scores(dataset, version, graphs, feats, T, 3)
        for M in HEADS_GRID["M"]:
            phi = heads_embeddings(graphs, feats, HeadsParams(T=T, r=3, M=M),
                                   scores=scores, constant_weights=True)
            for g in HEADS_GRID["gamma"]:
                for conv in HEADS_GRID["convention"]:
                    builders[f"T{T}_M{M}_g{g}_{conv}"] = (
                        lambda tr, phi=phi, g=g, conv=conv: heads_kernel(
                            graphs, feats, HeadsParams(gamma=g, gamma_convention=conv),
                            tr, phi=phi))
    return nested_cv("heads_constant_w", dataset, version, y, plan, builders,
                     max_repeats=max_repeats)




def get_seeds_profiles(dataset, version, graphs, cfg: SeedsConfig):
    """Node entropy profiles, cached on the fields that actually determine them.

    The profiles are the only expensive stage (one eigendecomposition per vertex
    and radius) and they do not depend on the number of strata, the quantile
    count, the attribute scaling or which blocks are active.  Keying the cache on
    the whole configuration -- as the block cache must -- therefore recomputed
    identical eigendecompositions once per grid point.  On the large social
    datasets that was the dominant cost of the whole run.
    """
    key = dict(kind="seeds_profiles", dataset=dataset, version=version,
               **cache_data_key(version, graphs, None), **profile_key(cfg))

    def compute():
        t0 = time.perf_counter()
        out = profiles_parallel(graphs, cfg, log=LOG)
        LOG.info("seeds profiles %s radii=%s kappa=%d: %.1fs", dataset, cfg.radii,
                 cfg.max_region, time.perf_counter() - t0)
        return out

    return cached("seeds_profiles", key, compute)


def get_seeds(dataset, version, graphs, feats, cfg: SeedsConfig):
    key = dict(kind="seeds", dataset=dataset, version=version,
               **cache_data_key(version, graphs, feats), **cfg.key())

    def compute():
        t0 = time.perf_counter()
        profs = get_seeds_profiles(dataset, version, graphs, cfg)
        out = build_seeds(graphs, feats, cfg, profiles=profs)
        LOG.info("seeds %s radii=%s Q=%d: %.1fs", dataset, cfg.radii,
                 cfg.n_strata, time.perf_counter() - t0)
        return out

    return cached("seeds", key, compute)


def run_seeds(dataset, version, graphs, feats, y, plan, max_repeats,
              tag="seeds", budget=None, subsets=None):
    """SEEDS: the block library plus inner-CV selection over configurations,
    block subsets and the combination rule.  Nothing here sees a test fold."""
    budget = budget or budget_for(len(graphs), sum(g.n for g in graphs))
    if subsets is None:
        keep = budget.get("seeds_subsets")
        subsets = SEEDS_SUBSETS if keep is None else SEEDS_SUBSETS[:keep]
    
    builders = {}
    for rad in budget.get("seeds_radii", SEEDS_GRID["radii"]):
        for q in SEEDS_GRID["n_strata"]:
            cfg = SeedsConfig(radii=rad, n_strata=q)
            blocks = get_seeds(dataset, version, graphs, feats, cfg)
            for sub in subsets:
                for comb in SEEDS_GRID["combine"]:
                    k = f"R{len(rad)}_Q{q}_{'+'.join(x[:2] for x in sub)}_{comb}"
                    builders[k] = (
                        lambda tr, B=blocks, comb=comb, ub=sub:
                        seeds_kernel(B, tr, use_blocks=ub, combine=comb, gamma="median"))
    return nested_cv(tag, dataset, version, y, plan, builders,
                     c_grid=budget["c_grid"], max_repeats=max_repeats)


def run_seeds_fixed(dataset, version, graphs, feats, y, plan, max_repeats, budget=None):
    """Ablation: the full block library with no subset selection."""
    return run_seeds(dataset, version, graphs, feats, y, plan, max_repeats,
                     tag="seeds_fixed", budget=budget,
                     subsets=[SEEDS_SUBSETS[0]])


def run_seeds_ablation(dataset, version, graphs, feats, y, plan, max_repeats,
                       blocks_used, tag):
    """SEEDS restricted to one fixed subset of blocks (component ablation)."""
    return run_seeds(dataset, version, graphs, feats, y, plan, max_repeats,
                     tag=tag, subsets=[tuple(blocks_used)])


def run_seeds_cosnorm(dataset, version, graphs, feats, y, plan, max_repeats,
                      budget=None):
    """Ablation: identical pipeline with cosine-normalised node attributes.

    The only difference from ``seeds`` is ``normalize_attrs=True``.  It measures
    what the normalisation convention costs or gains, rather than asserting it.
    """
    budget = budget or budget_for(len(graphs), sum(g.n for g in graphs))
    keep = budget.get("seeds_subsets")
    subsets = SEEDS_SUBSETS if keep is None else SEEDS_SUBSETS[:keep]
    builders = {}
    for rad in SEEDS_GRID["radii"]:
        for q in SEEDS_GRID["n_strata"]:
            cfg = SeedsConfig(radii=rad, n_strata=q, normalize_attrs=True)
            blocks = get_seeds(dataset, version, graphs, feats, cfg)
            for sub in subsets:
                for comb in SEEDS_GRID["combine"]:
                    k = f"R{len(rad)}_Q{q}_{'+'.join(x[:2] for x in sub)}_{comb}"
                    builders[k] = (
                        lambda tr, B=blocks, comb=comb, ub=sub:
                        seeds_kernel(B, tr, use_blocks=ub, combine=comb, gamma="median"))
    return nested_cv("seeds_cosnorm", dataset, version, y, plan, builders,
                     c_grid=budget["c_grid"], max_repeats=max_repeats)


def run_seeds_sens(dataset, version, graphs, feats, y, plan, max_repeats,
                   tag, override, budget=None):
    """A single fixed SEEDS configuration, for the one-factor-at-a-time sweep.

    Only the SVM regularisation is selected in inner CV; the representation is
    fixed, so the reported accuracy is attributable to the configuration alone.
    """
    budget = budget or budget_for(len(graphs), sum(g.n for g in graphs))
    params = dict(SEEDS_SENS_REFERENCE)
    params.update(override)
    cfg = SeedsConfig(**params)
    blocks = get_seeds(dataset, version, graphs, feats, cfg)
    sub = SEEDS_SUBSETS[0]
    builders = {"fixed": (lambda tr, B=blocks, ub=sub:
                          seeds_kernel(B, tr, use_blocks=ub, combine="sum",
                                       gamma="median"))}
    return nested_cv(tag, dataset, version, y, plan, builders,
                     c_grid=budget["c_grid"], max_repeats=max_repeats)


















def run_wwl(dataset, version, graphs, feats, y, plan, max_repeats, depth=2):
    """Wasserstein Weisfeiler-Lehman baseline (Togninalli et al., NeurIPS 2019).

    Continuous WL embeddings, exact 1-Wasserstein distance between the node
    embedding clouds, Laplacian kernel ``exp(-lambda W_1)``.  Like the original,
    the resulting kernel is not guaranteed PSD; it is evaluated with the same
    spectral-correction options offered to the similarity variants.
    """
    import ot as pot

    embs = []
    for g, f in zip(graphs, feats):
        x = f.copy()
        cur = x
        acc = [cur]
        for _ in range(depth):
            nxt = np.empty_like(cur)
            for v in range(g.n):
                nb = g.neighbours[v]
                nxt[v] = 0.5 * (cur[v] + (cur[nb].mean(axis=0) if nb.size else cur[v]))
            cur = nxt
            acc.append(cur)
        embs.append(np.hstack(acc))
    n = len(graphs)
    d = wwl_distances(embs, log=LOG)

    def builder(tr, lam):
        sub = d[np.ix_(tr, tr)]
        iu = np.triu_indices(sub.shape[0], 1)
        med = float(np.median(sub[iu])) if iu[0].size else 1.0
        k = np.exp(-lam * d / max(med, 1e-12))
        return 0.5 * (k + k.T), {"lambda": lam, "median_W1": med}

    builders = {f"lam{l}": (lambda tr, l=l: builder(tr, l)) for l in (0.5, 1.0, 2.0)}
    return nested_cv("wwl", dataset, version, y, plan, builders,
                     corrections=("none", "clip"), max_repeats=max_repeats)


# --------------------------------------------------------------------------- #
def ensure_grakel(dataset: str, version: str, kernels: list[str]) -> dict[str, np.ndarray]:
    out_dir = ROOT / "results" / "cache" / "grakel" / f"{dataset}__{version}"
    bundle = out_dir / "bundle.npz"
    if not bundle.exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "export_for_grakel.py"),
                        "--dataset", dataset, "--version", version, "--out", str(bundle)],
                       check=True)
    missing = [k for k in kernels if not (out_dir / f"{k}.npy").exists()]
    if missing:
        # Per-kernel wall-clock cap, enforced here rather than inside the worker:
        # each kernel runs in its own process so that one that does not finish is
        # killed and recorded as a timeout, instead of stalling the whole queue.
        # A kernel with no Gram matrix leaves an empty table cell; we never fill
        # such a cell with a number obtained under different conditions.
        timeout = float(os.environ.get("GRAKEL_TIMEOUT_SECONDS", "3600"))
        status_path = out_dir / "grakel_status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        for k in missing:
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    [GRAKEL_PY, str(ROOT / "scripts" / "run_grakel_baselines.py"),
                     "--bundle", str(bundle), "--out", str(out_dir), "--kernels", k],
                    check=False, timeout=timeout)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                status[k] = {"status": "timeout", "limit_seconds": timeout}
                LOG.warning("grakel %s on %s[%s]: TIMEOUT after %.0fs (recorded)",
                            k, dataset, version, timeout)
                continue
            ok = (out_dir / f"{k}.npy").exists()
            if ok:
                state = "ok"
            elif rc in (137, -9):
                # SIGKILL from the kernel out-of-memory killer.  Distinguished
                # from an ordinary failure because it says something specific:
                # the baseline did not fit the memory budget of this machine.
                state = "out_of_memory"
            else:
                state = "failed"
            status[k] = {"status": state, "seconds": time.perf_counter() - t0,
                         "returncode": rc,
                         "memory_budget_gb": MEMORY_BUDGET_GB}
            if not ok:
                LOG.warning("grakel %s on %s[%s]: %s (rc=%s, recorded)",
                            k, dataset, version, state, rc)
        atomic_write_json(status_path, status)
    grams = {}
    for k in kernels:
        p = out_dir / f"{k}.npy"
        if p.exists():
            grams[k] = np.load(p)
    return grams


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--version", default="original")
    ap.add_argument("--methods", nargs="*", default=["all"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--outer", type=int, default=10)
    ap.add_argument("--inner", type=int, default=5)
    ap.add_argument("--max-repeats", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    set_seed(20250817)
    RAW.mkdir(parents=True, exist_ok=True)
    ds, ver = args.dataset, args.version
    graphs, y = load_dataset(ds, ver)
    feats = node_features(graphs, REGISTRY[ds])
    plan = make_splits(y, ds, ver, n_outer=args.outer, n_inner=args.inner, repeats=args.repeats)
    if plan.note:
        LOG.warning("%s split note: %s", ds, plan.note)

    want = set(args.methods)
    allm = "all" in want

    def todo(name: str) -> bool:
        if not (allm or name in want):
            return False
        if result_path(ds, ver, name).exists() and not args.force:
            LOG.info("skip %s (exists)", name)
            return False
        return True

    budget = budget_for(len(graphs), sum(g.n for g in graphs))
    save_result._budget = dict(budget)
    mr = args.max_repeats if args.max_repeats is not None else budget["max_repeats"]
    if budget["reduced"]:
        LOG.warning("compute budget: %s", budget["reason"])

    if todo("majority"):
        save_result(run_majority(ds, ver, y, plan, mr))
    if todo("size_features"):
        save_result(run_feature_baseline("size_features", size_features(graphs), ds, ver, y, plan, mr, budget))
    if todo("degree_hist"):
        save_result(run_feature_baseline("degree_hist", degree_histogram_features(graphs), ds, ver, y, plan, mr, budget))
    if todo("attr_mean"):
        save_result(run_feature_baseline("attr_mean", label_histogram_features(graphs, feats), ds, ver, y, plan, mr, budget))

    grakel_wanted = [k for k in GRAKEL_KERNELS if allm or k in want]
    if grakel_wanted and any(todo(k) for k in grakel_wanted):
        grams = ensure_grakel(ds, ver, grakel_wanted)
        for name, k in grams.items():
            if todo(name):
                save_result(run_precomputed(name, k, ds, ver, y, plan, mr, budget))

    if todo("heads"):
        save_result(run_heads(ds, ver, graphs, feats, y, plan, mr, budget=budget))
    if todo("heads_paper"):
        save_result(run_heads_paper_defaults(ds, ver, graphs, feats, y, plan, mr, "inv_sq"))
    if todo("heads_paper_scaleconv"):
        save_result(run_heads_paper_defaults(ds, ver, graphs, feats, y, plan, mr, "scale"))
    if todo("heads_constant_w"):
        save_result(run_heads_constant_weights(ds, ver, graphs, feats, y, plan, mr))
    if todo("seeds"):
        save_result(run_seeds(ds, ver, graphs, feats, y, plan, mr, budget=budget))
    if todo("seeds_fixed"):
        save_result(run_seeds_fixed(ds, ver, graphs, feats, y, plan, mr, budget=budget))
    for tag, blk in [("seeds_entropy", ("entropy",)), ("seeds_strata", ("strata",)),
                     ("seeds_attrmean", ("attrmean",)),
                     ("seeds_weighted", ("weighted",)),
                     ("seeds_no_entropy", ("strata", "attrmean", "weighted", "size")),
                     ("seeds_no_strata", ("entropy", "attrmean", "weighted", "size")),
                     ("seeds_no_attrmean", ("entropy", "strata", "weighted", "size")),
                     ("seeds_no_weighted", ("entropy", "strata", "attrmean", "size"))]:
        if todo(tag):
            save_result(run_seeds_ablation(ds, ver, graphs, feats, y, plan, mr, blk, tag))
    if todo("seeds_cosnorm"):
        save_result(run_seeds_cosnorm(ds, ver, graphs, feats, y, plan, mr, budget=budget))
    for tag, over in SEEDS_SENS.items():
        if todo(tag):
            save_result(run_seeds_sens(ds, ver, graphs, feats, y, plan, mr, tag, over,
                                       budget=budget))
    if todo("wwl"):
        # The transport baseline solves one exact optimal-transport problem per
        # pair of graphs.  Above this many pairs it is not runnable within any
        # budget we have, so we record that fact -- with the pair count and the
        # measured per-pair rate from Section "Behaviour at Scale" -- instead of
        # either letting it run indefinitely or leaving the row silently absent.
        n_pairs = len(graphs) * (len(graphs) - 1) // 2
        if n_pairs > WWL_MAX_PAIRS:
            note = {"status": "not_run", "reason": "infeasible_pair_count",
                    "n_graphs": len(graphs), "n_pairs": n_pairs,
                    "limit_pairs": WWL_MAX_PAIRS,
                    "detail": ("exact optimal transport is solved once per graph "
                               "pair; the pair count exceeds the wall-clock budget "
                               "of this study. The cost is measured directly on "
                               "prefixes of this dataset instead.")}
            atomic_write_json(result_path(ds, ver, "wwl__not_run"), note)
            LOG.warning("SKIPPED wwl %s: %d pairs exceeds limit %d (recorded)",
                        ds, n_pairs, WWL_MAX_PAIRS)
        else:
            save_result(run_wwl(ds, ver, graphs, feats, y, plan, mr))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
