"""Dataset loading and the node-feature policy.

Every graph is stored as an :class:`AttrGraph`.  Two on-disk formats are read:
the original TU Dortmund plain-text format and the single-file ``pytorch_DGCNN``
format (see ``scripts/download_data.py`` for provenance and checksums).

Feature policy (fixed **before** any result was inspected, see
``configs/datasets.yaml``):

``labels``
    Discrete node labels one-hot encoded.  The encoding vocabulary is the set of
    labels appearing in the dataset; this is a property of the *input files*, not
    of the target variable, and is applied identically to every method.
``attributes``
    Continuous node attributes used verbatim.
``both``
    ``[one_hot(label) | attributes]`` concatenated.
``degree``
    No node information in the source files: one-hot degree with a cap.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import scipy.sparse as sp

from .utils import get_logger

LOG = get_logger(__name__)
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

FeaturePolicy = Literal["labels", "attributes", "both", "degree"]


@dataclass
class AttrGraph:
    """An undirected attributed graph.

    Attributes
    ----------
    n : number of nodes.
    edges : ``(m, 2)`` int array of undirected edges, each stored once, ``u < v``.
    node_labels : ``(n,)`` int array of discrete labels, or ``None``.
    node_attrs : ``(n, d)`` float array of continuous attributes, or ``None``.
    edge_labels : ``(m,)`` int array of discrete edge labels, or ``None``.
    edge_attrs : ``(m, k)`` float array of continuous edge attributes, or ``None``.
    y : integer graph label.
    """

    n: int
    edges: np.ndarray
    y: int
    node_labels: np.ndarray | None = None
    node_attrs: np.ndarray | None = None
    edge_labels: np.ndarray | None = None      # (m,) int, aligned with ``edges``
    edge_attrs: np.ndarray | None = None       # (m, k) float, aligned with ``edges``
    _adj: sp.csr_matrix | None = field(default=None, repr=False, compare=False)
    _nbrs: list[np.ndarray] | None = field(default=None, repr=False, compare=False)

    @property
    def m(self) -> int:
        return int(self.edges.shape[0])

    @property
    def adj(self) -> sp.csr_matrix:
        """Symmetric unweighted adjacency (cached)."""
        if self._adj is None:
            if self.m:
                r = np.concatenate([self.edges[:, 0], self.edges[:, 1]])
                c = np.concatenate([self.edges[:, 1], self.edges[:, 0]])
                data = np.ones(r.size, dtype=np.float64)
            else:
                r = c = np.zeros(0, dtype=np.int64)
                data = np.zeros(0, dtype=np.float64)
            a = sp.coo_matrix((data, (r, c)), shape=(self.n, self.n)).tocsr()
            a.data[:] = 1.0  # collapse any duplicate edges
            a.setdiag(0.0)
            a.eliminate_zeros()
            self._adj = a
        return self._adj

    @property
    def neighbours(self) -> list[np.ndarray]:
        """Sorted neighbour index arrays (cached)."""
        if self._nbrs is None:
            a = self.adj
            self._nbrs = [
                np.sort(a.indices[a.indptr[i] : a.indptr[i + 1]]) for i in range(self.n)
            ]
        return self._nbrs

    @property
    def degrees(self) -> np.ndarray:
        return np.asarray(self.adj.sum(axis=1)).ravel().astype(np.int64)

    def adj_for_edge_label(self, label: int) -> sp.csr_matrix:
        """Adjacency restricted to edges carrying ``label`` (relational slice).

        Used to build one propagation operator per edge type; falls
        back to the full adjacency when the dataset has no edge labels.
        """
        if self.edge_labels is None or self.m == 0:
            return self.adj
        keep = self.edges[self.edge_labels == label]
        if keep.size == 0:
            return sp.csr_matrix((self.n, self.n))
        r = np.concatenate([keep[:, 0], keep[:, 1]])
        c = np.concatenate([keep[:, 1], keep[:, 0]])
        a = sp.coo_matrix((np.ones(r.size), (r, c)), shape=(self.n, self.n)).tocsr()
        a.data[:] = 1.0
        a.setdiag(0.0)
        a.eliminate_zeros()
        return a


# --------------------------------------------------------------------------- #
# readers
# --------------------------------------------------------------------------- #
def _read_tu(name: str, folder: Path) -> list[AttrGraph]:
    def path(suf: str) -> Path:
        return folder / f"{name}{suf}"

    edges = np.atleast_2d(np.loadtxt(path("_A.txt"), delimiter=",", dtype=np.int64)) - 1
    gind = np.atleast_1d(np.loadtxt(path("_graph_indicator.txt"), dtype=np.int64)) - 1
    # Some releases write integral class labels in float form ("1.0"); read as
    # float and cast, refusing anything that is not actually integral rather than
    # silently truncating a genuine real-valued target.
    _raw_glab = np.atleast_1d(np.loadtxt(path("_graph_labels.txt"), dtype=np.float64))
    if not np.all(_raw_glab == np.round(_raw_glab)):
        raise ValueError(f"{name}: non-integral graph labels; not a classification target")
    glab = _raw_glab.astype(np.int64)
    nlab = (
        np.loadtxt(path("_node_labels.txt"), dtype=np.int64)
        if path("_node_labels.txt").exists()
        else None
    )
    nattr = (
        np.atleast_2d(np.loadtxt(path("_node_attributes.txt"), delimiter=","))
        if path("_node_attributes.txt").exists()
        else None
    )
    if nattr is not None and nattr.shape[0] != gind.size:
        nattr = nattr.reshape(gind.size, -1)
    elab_all = (
        np.loadtxt(path("_edge_labels.txt"), dtype=np.int64)
        if path("_edge_labels.txt").exists()
        else None
    )
    eattr_all = (
        np.atleast_2d(np.loadtxt(path("_edge_attributes.txt"), delimiter=","))
        if path("_edge_attributes.txt").exists()
        else None
    )
    if eattr_all is not None and eattr_all.shape[0] != edges.shape[0]:
        eattr_all = eattr_all.reshape(edges.shape[0], -1)

    n_graphs = int(gind.max()) + 1
    # node id ranges per graph (TU guarantees contiguity)
    order = np.argsort(gind, kind="stable")
    assert np.all(order == np.arange(gind.size)), "TU node ids must be contiguous"
    starts = np.searchsorted(gind, np.arange(n_graphs), side="left")
    stops = np.searchsorted(gind, np.arange(n_graphs), side="right")

    # bucket edges by graph using the source endpoint
    e_graph = gind[edges[:, 0]]
    e_order = np.argsort(e_graph, kind="stable")
    edges_sorted = edges[e_order]
    elab_sorted = None if elab_all is None else elab_all[e_order]
    eattr_sorted = None if eattr_all is None else eattr_all[e_order]
    e_start = np.searchsorted(e_graph[e_order], np.arange(n_graphs), side="left")
    e_stop = np.searchsorted(e_graph[e_order], np.arange(n_graphs), side="right")

    graphs: list[AttrGraph] = []
    for g in range(n_graphs):
        s, t = int(starts[g]), int(stops[g])
        n = t - s
        lo, hi = int(e_start[g]), int(e_stop[g])
        e = edges_sorted[lo:hi] - s
        el = None if elab_sorted is None else elab_sorted[lo:hi]
        ea = None if eattr_sorted is None else eattr_sorted[lo:hi]
        if e.size:
            # Reduce the raw edge list to a simple undirected graph.  TU-format
            # releases are not consistent with each other: most list every
            # undirected edge in both orientations, but some mirrors list it
            # twice in the *same* orientation.  Filtering on ``u < v`` alone
            # handles the first convention and silently doubles the edge
            # multiset under the second, which inflates every degree.  We
            # therefore canonicalise each pair to ``(min, max)``, drop
            # self-loops, and keep the first occurrence of each distinct pair.
            can = np.sort(e, axis=1)
            ok = np.flatnonzero(can[:, 0] < can[:, 1])     # drops self-loops
            _, first = np.unique(can[ok], axis=0, return_index=True)
            sel = np.sort(ok[first])                       # keep original order
            e = can[sel]
            el = None if el is None else el[sel]
            ea = None if ea is None else ea[sel]
        else:
            e = np.zeros((0, 2), dtype=np.int64)
            el = None if el is None else el[:0]
            ea = None if ea is None else ea[:0]
        graphs.append(
            AttrGraph(
                n=n,
                edges=np.ascontiguousarray(e, dtype=np.int64),
                y=int(glab[g]),
                node_labels=None if nlab is None else nlab[s:t].copy(),
                node_attrs=None if nattr is None else np.ascontiguousarray(nattr[s:t], float),
                edge_labels=None if el is None else np.ascontiguousarray(el, dtype=np.int64),
                edge_attrs=None if ea is None else np.ascontiguousarray(ea, dtype=float),
            )
        )
    return graphs


def _read_dgcnn(name: str, folder: Path) -> list[AttrGraph]:
    """Read the ``pytorch_DGCNN`` single-file format.

    ::

        N
        n  y
        tag  m  nb_1 ... nb_m  [f_1 ... f_d]     x n
    """
    tokens_by_line = (folder / f"{name}.dgcnn.txt").read_text().splitlines()
    it = iter(tokens_by_line)
    n_graphs = int(next(it).strip())
    graphs: list[AttrGraph] = []
    for _ in range(n_graphs):
        n, y = (int(x) for x in next(it).split()[:2])
        tags = np.empty(n, dtype=np.int64)
        feats: list[np.ndarray] = []
        edge_list: list[tuple[int, int]] = []
        for u in range(n):
            row = next(it).split()
            tags[u] = int(row[0])
            deg = int(row[1])
            nbrs = [int(x) for x in row[2 : 2 + deg]]
            rest = row[2 + deg :]
            if rest:
                feats.append(np.asarray(rest, dtype=np.float64))
            for v in nbrs:
                if u < v:
                    edge_list.append((u, v))
                elif v < u:
                    edge_list.append((v, u))
        e = np.unique(np.asarray(edge_list, dtype=np.int64).reshape(-1, 2), axis=0)
        attrs = np.vstack(feats) if len(feats) == n else None
        graphs.append(AttrGraph(n=n, edges=e, y=y, node_labels=tags, node_attrs=attrs))
    return graphs


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
#: canonical dataset name -> declared feature policy.  The policy was fixed from
#: the *content of the input files* before any classification result was seen.
REGISTRY: dict[str, FeaturePolicy] = {
    # --- core: the datasets of the HEADS paper ---
    "MUTAG": "labels",
    "PTC_MR": "labels",
    "ENZYMES": "both",
    "PROTEINS_full": "both",
    "PROTEINS": "both",
    "AIDS": "both",
    "MSRC_21C": "labels",
    # --- pre-registered extension suite ---
    "NCI1": "labels",
    "NCI109": "labels",
    "DD": "labels",
    "BZR": "both",
    "COX2": "both",
    "IMDB-BINARY": "degree",
    "IMDB-MULTI": "degree",
    # --- large social datasets, added for the scalability study ---
    # No node labels and no node attributes: features are degree-derived, exactly
    # as for the IMDB pair.  COLLAB is available in both releases; REDDIT-BINARY
    # is only reachable in the isomorphism-deduplicated release, so it is loaded
    # with version="clean" and is NOT claimed comparable to published numbers on
    # the original 2000-graph release.
    "COLLAB": "degree",
    "REDDIT-BINARY": "degree",
    # --- controlled diagnostics (scripts/make_synthetic.py) ---
    # every graph is 4-regular on 24 nodes, so degree, size and edge count are
    # constant by construction and cannot carry the label
    "SYN-cycle": "degree",
    "SYN-attrcycle": "attributes",
    "SYN-assort": "attributes",
}

#: datasets of the HEADS paper, in the *original* TU release where obtainable
CORE_DATASETS = ["MUTAG", "ENZYMES", "PROTEINS_full", "AIDS", "MSRC_21C"]
#: pre-registered extension suite (fixed before inspecting any result)
EXTENSION_DATASETS = ["NCI1", "NCI109", "DD", "IMDB-BINARY", "IMDB-MULTI"]
#: large social datasets used only for the cost/scalability study.  They carry no
#: node attributes, so they are outside the regime the method targets; they are
#: included to measure how the construction behaves when graphs are large and
#: dense, not to argue for accuracy.
SCALE_DATASETS = ["COLLAB", "REDDIT-BINARY"]
#: cleaned (isomorphism-deduplicated) suite, Ivanov et al. arXiv:1910.12091
CLEAN_DATASETS = ["MUTAG", "PTC_MR", "ENZYMES", "PROTEINS", "AIDS", "MSRC_21C",
                  "BZR", "COX2", "NCI1", "IMDB-BINARY"]
#: controlled diagnostics; load with ``version="synthetic"``
SYNTHETIC_DATASETS = ["SYN-cycle", "SYN-attrcycle", "SYN-assort"]


def load_dataset(
    name: str, version: str = "original", root: Path | None = None
) -> tuple[list[AttrGraph], np.ndarray]:
    """Load ``name`` and return ``(graphs, y)`` with ``y`` re-indexed to ``0..C-1``.

    ``version`` is ``"original"`` (the TU Dortmund release used by HEADS and by
    the published literature) or ``"clean"`` (isomorphism-deduplicated).
    """
    if name not in REGISTRY:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(REGISTRY)}")
    folder = (root or RAW) / version / name
    if not folder.exists():
        raise FileNotFoundError(f"{folder} missing - run scripts/download_data.py")
    dgcnn_file = folder / f"{name}.dgcnn.txt"
    graphs = _read_dgcnn(name, folder) if dgcnn_file.exists() else _read_tu(name, folder)
    raw_y = np.array([g.y for g in graphs])
    classes = np.unique(raw_y)
    remap = {c: i for i, c in enumerate(classes)}
    y = np.array([remap[v] for v in raw_y], dtype=np.int64)
    for g, yy in zip(graphs, y):
        g.y = int(yy)
    LOG.info("loaded %s[%s]: %d graphs, %d classes", name, version, len(graphs), classes.size)
    return graphs, y


def node_features(
    graphs: list[AttrGraph],
    policy: FeaturePolicy,
    degree_cap: int = 30,
) -> list[np.ndarray]:
    """Materialise per-graph node-feature matrices under a declared ``policy``.

    The one-hot vocabularies (labels, capped degree) are derived from the *input
    files* only and never from the target variable, so they are identical for
    every method and every fold.  ``degree_cap`` is fixed a priori.
    """
    out: list[np.ndarray] = []
    if policy in ("labels", "both"):
        all_lab = np.concatenate(
            [g.node_labels for g in graphs if g.node_labels is not None] or [np.zeros(1, int)]
        )
        vocab = {v: i for i, v in enumerate(np.unique(all_lab))}
    for g in graphs:
        blocks: list[np.ndarray] = []
        if policy in ("labels", "both") and g.node_labels is not None:
            oh = np.zeros((g.n, len(vocab)))
            oh[np.arange(g.n), [vocab[int(v)] for v in g.node_labels]] = 1.0
            blocks.append(oh)
        if policy in ("attributes", "both") and g.node_attrs is not None:
            blocks.append(np.asarray(g.node_attrs, dtype=np.float64))
        if policy == "degree" or not blocks:
            d = np.minimum(g.degrees, degree_cap)
            oh = np.zeros((g.n, degree_cap + 1))
            oh[np.arange(g.n), d] = 1.0
            blocks.append(oh)
        out.append(np.hstack(blocks) if len(blocks) > 1 else blocks[0])
    return out


def dataset_statistics(name: str, graphs: list[AttrGraph], y: np.ndarray) -> dict:
    """Descriptive statistics for the dataset table."""
    ns = np.array([g.n for g in graphs])
    ms = np.array([g.m for g in graphs])
    counts = np.bincount(y)
    policy = REGISTRY[name]
    feats = node_features(graphs, policy)
    return {
        "dataset": name,
        "n_graphs": len(graphs),
        "n_classes": int(counts.size),
        "imbalance_ratio": round(float(counts.max() / counts.min()), 2),
        "class_counts": counts.tolist(),
        "avg_nodes": round(float(ns.mean()), 2),
        "avg_edges": round(float(ms.mean()), 2),
        "max_nodes": int(ns.max()),
        "has_node_labels": bool(graphs[0].node_labels is not None),
        "has_node_attrs": bool(graphs[0].node_attrs is not None),
        "has_edge_labels": bool(graphs[0].edge_labels is not None),
        "n_edge_label_types": int(
            np.unique(np.concatenate([g.edge_labels for g in graphs
                                      if g.edge_labels is not None and g.edge_labels.size])).size
        ) if any(g.edge_labels is not None and g.edge_labels.size for g in graphs) else 0,
        "has_edge_attrs": bool(graphs[0].edge_attrs is not None),
        "feature_policy": policy,
        "feature_dim": int(feats[0].shape[1]),
        "n_isolated_total": int(sum(int((g.degrees == 0).sum()) for g in graphs)),
        "n_disconnected_graphs": int(sum(1 for g in graphs if _is_disconnected(g))),
    }


def _is_disconnected(g: AttrGraph) -> bool:
    if g.n <= 1:
        return False
    n_comp, _ = sp.csgraph.connected_components(g.adj, directed=False)
    return n_comp > 1


_SAFE = re.compile(r"[^A-Za-z0-9_.-]")


def slug(text: str) -> str:
    return _SAFE.sub("_", text)
