"""SEEDS: Stratified Entropy Embedding with Deterministic Sampling.

An explicit, finite-dimensional feature map for attributed graphs.  A graph is
represented by pooling its node attributes *inside strata defined by a local
structural score*, rather than by a single aggregate over all vertices.

Why stratify
------------
A widespread and computationally attractive family of attributed-graph
representations scores every vertex by some local structural statistic
``s(v)`` and returns the weighted aggregate ``phi(G) = sum_v s(v) * a_v`` in
``R^D``, where ``a_v`` is the attribute vector of ``v`` and ``D`` its dimension.
Whatever ``s`` is, the image of this map lies in ``R^D``: the design matrix over
``N`` graphs has rank at most ``D`` however large ``N`` and the graphs are, and
all structural information is forced through scalar weights.  In particular the
*association* between attribute values and structural position -- which
attributes sit at which kind of vertex -- is not represented at all, since two
graphs that permute their attributes across structurally distinct vertices can
share the same aggregate.

SEEDS keeps the aggregate as one block among several and adds the association:
vertices are partitioned by within-graph quantiles of the structural score and
attributes are pooled inside each part, yielding ``Q x D`` coordinates that are
not confined to a ``D``-dimensional image (Proposition ``rank``).

The three ingredients
---------------------

``canonical multi-scale neighbourhoods``
    Each vertex is described from the balls ``B_h(v)`` of radius ``h`` in
    ``radii``.  Balls are canonical -- ``B_h(pi(v)) = pi(B_h(v))`` for every
    permutation ``pi`` -- unlike size-capped samplers, which must break ties and
    therefore depend on the vertex numbering.  When a ball exceeds the cost cap
    ``max_region`` the radius backs off to the largest ``h`` that fits; the
    back-off depends only on invariant quantities, so exact invariance survives
    it (Proposition ``invariance``).

``multi-channel entropy profile``
    Each neighbourhood ``R`` is summarised by three channels: the von Neumann
    entropy of the density matrix ``rho = L_R / tr(L_R)``, which is a genuine
    probability spectrum and hence provably lies in ``[0, log|R|]``
    (Proposition ``entropy-range``); the Renyi-2 entropy, available in closed
    form as ``-log(||L_R||_F^2 / tr(L_R)^2)`` with no eigendecomposition at all;
    and the Shannon entropy of the local degree distribution, which is purely
    combinatorial.  The trace normalisation is not cosmetic: without it the
    surrogate is not an entropy and its leading term is strictly negative on
    every connected region with at least two vertices (Remark
    ``normalisation``).

``entropy-stratified pooling``
    Every vertex is kept.  Strata are within-graph quantiles of one channel of
    the profile, so they are functions of the score *multiset* and therefore
    invariant.  Because mathematically tied scores can differ in their last bits
    depending on the order the eigensolver receives the rows, scores are
    quantised to ``TIE_RESOLUTION`` before the quantile boundaries are applied;
    without this the map is invariant in exact arithmetic and *not* invariant in
    floating point.

Blocks
------
``entropy``   distributional statistics of the multi-scale node-entropy profile
              (mean, dispersion, quantiles per channel) -- structure only.
``strata``    attribute means within each entropy stratum -- the attribute /
              structure association, and the part that escapes the rank-``D``
              ceiling.
``attrmean``  global attribute composition (mean and dispersion), so that the
              classifier does not have to reconstruct composition from the
              association blocks.
``weighted``  the entropy-weighted attribute aggregate; the weighted-aggregate
              family described above is recovered as a special case
              (Remark ``containment``, which also states why that inclusion is
              not a performance guarantee on finite samples).
``size``      six coarse size statistics, so that the structure-free baselines
              lie inside the map by construction.

Which blocks are used is selected on inner folds only; no fixed subset is best
on every dataset, and the provenance of that choice is declared in the paper.

Every feature is a sum, mean or quantile over nodes, hence exactly permutation
invariant; every block is an explicit finite-dimensional vector, hence gives a
positive semidefinite kernel with no spectral correction.  The bandwidth of the
Gaussian kernel is set by the median heuristic on training rows only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import scipy.sparse as sp

from .data import AttrGraph

_EPS = 1e-12


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SeedsConfig:
    """Configuration of the SEEDS feature map."""

    radii: tuple[int, ...] = (1, 2)          # ball radii used as regions
    channels: tuple[str, ...] = ("vn", "renyi2", "deg")
    n_strata: int = 4                        # entropy quantile strata
    n_quantiles: int = 3                     # quantiles kept per entropy channel
    max_region: int = 60                     # cost cap; radius backs off if exceeded
    strata_channel: int = 0                  # which channel defines the strata
    #: Cosine-normalising node attributes discards their magnitude.  On datasets
    #: whose attributes are physico-chemical measurements rather than indicator
    #: vectors that magnitude is informative, so the default is to keep the raw
    #: values and expose the choice as a hyperparameter.
    normalize_attrs: bool = False
    use_entropy: bool = True
    use_strata: bool = True
    use_attrmean: bool = True
    use_weighted: bool = True
    use_size: bool = True
    use_edge_labels: bool = True

    def key(self) -> dict:
        return asdict(self)

    @property
    def n_channels(self) -> int:
        return len(self.radii) * len(self.channels)


# --------------------------------------------------------------------------- #
# regions: canonical balls with invariant radius back-off
# --------------------------------------------------------------------------- #
def ball(adj_indptr: np.ndarray, adj_indices: np.ndarray, root: int, radius: int,
         n: int) -> np.ndarray:
    """Vertices within ``radius`` hops of ``root``, as a sorted index array.

    The ball is a canonical function of the graph and the root: relabelling by
    ``pi`` maps ``B_h(v)`` to ``B_h(pi(v))`` exactly.  Size-capped samplers do
    not have this property -- they must break ties among equally eligible
    candidates and therefore depend on the vertex numbering -- which is why
    SEEDS uses radius balls and is exactly invariant.
    """
    seen = np.zeros(n, dtype=bool)
    seen[root] = True
    frontier = [root]
    for _ in range(radius):
        nxt: list[int] = []
        for u in frontier:
            for j in range(adj_indptr[u], adj_indptr[u + 1]):
                w = int(adj_indices[j])
                if not seen[w]:
                    seen[w] = True
                    nxt.append(w)
        if not nxt:
            break
        frontier = nxt
    return np.flatnonzero(seen)


def region_for(adj_indptr, adj_indices, root: int, radius: int, n: int,
               max_region: int) -> tuple[np.ndarray, int]:
    """The largest ball of radius ``<= radius`` that fits within ``max_region``.

    Backing off by *radius* rather than truncating the ball is what keeps the
    construction invariant: the effective radius is chosen by a comparison of
    invariant quantities (ball sizes), never by node index.  Returns the region
    and the effective radius actually used, which we record so the paper can
    report how often the cap binds instead of asserting that it does not.
    """
    eff = radius
    while eff >= 1:
        idx = ball(adj_indptr, adj_indices, root, eff, n)
        if idx.size <= max_region or eff == 1:
            return idx, eff
        eff -= 1
    return np.array([root], dtype=np.int64), 0


# --------------------------------------------------------------------------- #
# entropy channels
# --------------------------------------------------------------------------- #
def region_entropies(sub: np.ndarray, channels: tuple[str, ...]) -> np.ndarray:
    """Entropy channels of one region, all normalised to ``[0, 1]``.

    ``vn``      von Neumann entropy of ``rho = L / tr(L)``, divided by
                ``log|R|`` so that regions of different size are comparable.
                Non-negative by construction, because ``rho`` has unit trace
                and non-negative spectrum.
    ``renyi2``  Renyi-2 entropy ``-log tr(rho^2)``, also divided by ``log|R|``.
                Computable in closed form from ``||L||_F`` and ``tr(L)`` with no
                eigendecomposition, which is what makes the multi-scale profile
                affordable.
    ``deg``     Shannon entropy of the degree distribution inside the region,
                divided by ``log|R|``.
    """
    k = sub.shape[0]
    out = np.zeros(len(channels), dtype=np.float64)
    if k <= 1:
        return out
    log_k = np.log(k)
    deg = sub.sum(axis=1)
    tr = float(deg.sum())
    need_ev = "vn" in channels
    ev = None
    if need_ev and tr > _EPS:
        lap = np.diag(deg) - sub
        ev = np.clip(np.linalg.eigvalsh(lap), 0.0, None)
    for i, c in enumerate(channels):
        if c == "vn":
            if ev is None or tr <= _EPS:
                continue
            lam = ev / tr
            lam = lam[lam > _EPS]
            out[i] = float(-(lam * np.log(lam)).sum()) / log_k
        elif c == "renyi2":
            if tr <= _EPS:
                continue
            # tr(rho^2) = ||L||_F^2 / tr(L)^2, and ||L||_F^2 = sum(deg^2) + sum(A^2)
            fro2 = float((deg ** 2).sum() + (sub ** 2).sum())
            p2 = fro2 / (tr ** 2)
            out[i] = float(-np.log(max(p2, _EPS))) / log_k
        elif c == "deg":
            s = deg.sum()
            if s <= _EPS:
                continue
            p = deg[deg > _EPS] / s
            out[i] = float(-(p * np.log(p)).sum()) / log_k
        else:
            raise ValueError(f"unknown entropy channel {c!r}")
    return np.clip(out, 0.0, None)


def node_entropy_profiles(graph: AttrGraph, cfg: SeedsConfig,
                          adj: sp.csr_matrix | None = None
                          ) -> tuple[np.ndarray, np.ndarray]:
    """``(n, n_channels)`` entropy profile per node, plus the effective radii.

    Depends only on the graph and the configuration -- never on labels, never on
    the split -- so it is computed once per dataset and reused across the whole
    hyperparameter grid and every fold.
    """
    n = graph.n
    if n == 0:
        return np.zeros((0, cfg.n_channels)), np.zeros(0, dtype=np.int64)
    a = (graph.adj if adj is None else adj).tocsr()
    indptr, indices = a.indptr, a.indices
    dense_cache: dict[tuple[int, ...], np.ndarray] = {}
    prof = np.zeros((n, cfg.n_channels), dtype=np.float64)
    effr = np.zeros((n, len(cfg.radii)), dtype=np.int64)
    a_dense_ok = n <= 2000
    a_dense = a.toarray() if a_dense_ok else None
    for v in range(n):
        col = 0
        for ri, radius in enumerate(cfg.radii):
            idx, eff = region_for(indptr, indices, v, radius, n, cfg.max_region)
            effr[v, ri] = eff
            key = tuple(idx.tolist())
            sub = dense_cache.get(key)
            if sub is None:
                sub = (a_dense[np.ix_(idx, idx)] if a_dense_ok
                       else a[idx][:, idx].toarray())
                if len(dense_cache) < 4096:
                    dense_cache[key] = sub
            prof[v, col:col + len(cfg.channels)] = region_entropies(sub, cfg.channels)
            col += len(cfg.channels)
    return prof, effr


# --------------------------------------------------------------------------- #
# blocks
# --------------------------------------------------------------------------- #
def _quantiles(x: np.ndarray, q: int) -> np.ndarray:
    """``q`` interior quantiles of a vector; invariant because it depends only on
    the multiset of values."""
    if x.size == 0:
        return np.zeros(q)
    levels = np.linspace(0.0, 1.0, q + 2)[1:-1]
    return np.quantile(x, levels)


def entropy_block(prof: np.ndarray, cfg: SeedsConfig) -> np.ndarray:
    """Distributional statistics of the node-entropy profile.

    Representations that use the structural score only as a weight on
    attributes discard this family entirely: two graphs with identical
    attributes but very different score distributions then receive identical
    descriptors.  Keeping the profile itself costs ``|channels|(2 + q)``
    coordinates and is independent of the attribute dimension.
    """
    if prof.size == 0:
        return np.zeros(cfg.n_channels * (2 + cfg.n_quantiles))
    out = []
    for c in range(prof.shape[1]):
        col = prof[:, c]
        out.append(np.array([col.mean(), col.std()]))
        out.append(_quantiles(col, cfg.n_quantiles))
    return np.concatenate(out)


#: Scores are quantised to this resolution before stratification.  See
#: ``strata_assignment`` for why exact invariance depends on it.
TIE_RESOLUTION = 1e-9


def strata_assignment(score: np.ndarray, q: int,
                      resolution: float = TIE_RESOLUTION) -> np.ndarray:
    """Assign nodes to ``q`` strata by within-graph entropy quantiles.

    Boundaries are quantiles of the score multiset, so in exact arithmetic the
    assignment is a function of the values alone and is therefore invariant.

    In floating-point arithmetic that is not enough, and the gap is not
    academic.  Vertices whose neighbourhoods are isomorphic have mathematically
    identical scores, but the eigensolver returns values that differ in the last
    few bits depending on the order of the rows it is handed.  When a quantile
    boundary falls between two such values, the vertices are placed in different
    strata, the stratum means change, and the representation stops being a
    function of the graph -- while every other block remains invariant, which
    makes the symptom easy to misattribute.

    We therefore quantise the scores to a fixed resolution before computing the
    boundaries and the assignment.  Vertices whose scores agree to that
    resolution are then exactly tied, are assigned together, and the invariance
    of Proposition (invariance) holds numerically and not only in principle.
    """
    n = score.size
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if q <= 1:
        return np.zeros(n, dtype=np.int64)
    s = np.round(np.asarray(score, dtype=np.float64) / resolution) * resolution
    edges = np.quantile(s, np.linspace(0.0, 1.0, q + 1)[1:-1])
    edges = np.round(edges / resolution) * resolution
    return np.searchsorted(edges, s, side="right").astype(np.int64)


def strata_block(prof: np.ndarray, attrs: np.ndarray, cfg: SeedsConfig) -> np.ndarray:
    """Mean attribute vector within each entropy stratum, plus stratum occupancy.

    This is the block that escapes the rank-``D`` ceiling of a single weighted
    aggregate: instead of one weighted attribute sum, it records *which*
    attributes sit at *which* entropy level, giving ``Q x D`` coordinates plus
    ``Q`` occupancies.
    """
    q, d = cfg.n_strata, attrs.shape[1]
    if prof.size == 0:
        return np.zeros(q * d + q)
    lab = strata_assignment(prof[:, min(cfg.strata_channel, prof.shape[1] - 1)], q)
    n = attrs.shape[0]
    pooled = np.zeros((q, d))
    occ = np.zeros(q)
    for s in range(q):
        m = lab == s
        occ[s] = m.sum() / max(n, 1)
        if m.any():
            pooled[s] = attrs[m].mean(axis=0)
    return np.concatenate([pooled.ravel(), occ])


def attrmean_block(attrs: np.ndarray) -> np.ndarray:
    """Global attribute composition: the mean and dispersion of the node features.

    This block carries no structural information at all, and that is precisely
    why it is here.  Attribute composition and attribute--structure *coupling*
    are different signals, and a representation that only exposes the coupling
    forces the classifier to recover the composition from it.  Keeping the two in
    separate blocks lets the kernel weight them independently, and makes the
    structure-free attribute baseline an explicit coordinate of the map rather
    than a quantity implied by it.
    """
    if attrs.size == 0:
        return np.zeros(0)
    return np.concatenate([attrs.mean(axis=0), attrs.std(axis=0)])


def weighted_block(prof: np.ndarray, attrs: np.ndarray) -> np.ndarray:
    """Entropy-weighted attribute sums, one per entropy channel.

    With a single channel this is the weighted-aggregate descriptor of
    Section 2 taken over all vertices (Remark ``containment``).  Keeping it as
    a block means the aggregate lies in the span of the SEEDS map; that is a
    statement about representable functions only, and does not imply better
    generalisation on a finite sample -- our own ablation contains a dataset
    where adding a block lowers accuracy.
    """
    if prof.size == 0:
        return np.zeros(attrs.shape[1] if attrs.ndim == 2 else 0)
    n = max(attrs.shape[0], 1)
    return (prof.T @ attrs).ravel() / n


def _size_block(g: AttrGraph) -> np.ndarray:
    n, m = g.n, g.m
    deg = g.degrees if n else np.zeros(0)
    density = 0.0 if n < 2 else 2.0 * m / (n * (n - 1))
    ncomp = int(sp.csgraph.connected_components(g.adj, directed=False)[0]) if n else 0
    return np.array([np.log1p(n), np.log1p(m), density,
                     float(deg.mean()) if n else 0.0,
                     float(deg.max()) / max(n, 1) if n else 0.0,
                     ncomp / max(n, 1)], dtype=float)


# --------------------------------------------------------------------------- #
# the feature map
# --------------------------------------------------------------------------- #
def normalise_attributes(feats: np.ndarray) -> np.ndarray:
    """Cosine normalisation of node attributes, the convention used by several
    weighted-aggregate descriptors.  A zero attribute vector stays zero, which
    is the only choice that keeps the weighted sum bilinear.  Disabled by
    default: normalisation discards attribute magnitude, which is informative
    when attributes are physico-chemical measurements rather than indicators."""
    nrm = np.linalg.norm(feats, axis=1, keepdims=True)
    return np.divide(feats, nrm, out=np.zeros_like(feats, dtype=float), where=nrm > _EPS)


def seeds_features(graph: AttrGraph, feats: np.ndarray, cfg: SeedsConfig,
                   edge_vocab: tuple[int, ...] = (),
                   prof: np.ndarray | None = None,
                   rel_profs: dict[int, np.ndarray] | None = None
                   ) -> dict[str, np.ndarray]:
    """SEEDS blocks for one graph, kept separate so they can be weighted and ablated.

    ``prof`` and ``rel_profs`` may be supplied by the caller.  They are the only
    expensive part of the computation and they depend on strictly fewer fields of
    ``cfg`` than the blocks do -- on the radii, the channels and the region cap,
    but not on the number of strata, the quantile count, the attribute scaling or
    which blocks are switched on.  Passing them in lets one profile computation
    serve a whole grid; see :func:`seeds_profiles`.
    """
    d = feats.shape[1]
    if prof is None:
        prof, _ = node_entropy_profiles(graph, cfg)
    attrs = normalise_attributes(np.asarray(feats, float)) if cfg.normalize_attrs \
        else np.asarray(feats, float)

    blocks: dict[str, np.ndarray] = {}
    if cfg.use_entropy:
        ent = [entropy_block(prof, cfg)]
        # one relational entropy profile per edge type: a region reached through a
        # different bond type is a different region
        if cfg.use_edge_labels and edge_vocab and graph.m:
            for lab in edge_vocab:
                if rel_profs is not None and int(lab) in rel_profs:
                    p_l = rel_profs[int(lab)]
                else:
                    p_l, _ = node_entropy_profiles(
                        graph, cfg, adj=graph.adj_for_edge_label(int(lab)))
                ent.append(entropy_block(p_l, cfg))
        blocks["entropy"] = np.concatenate(ent)
    if cfg.use_strata:
        blocks["strata"] = strata_block(prof, attrs, cfg)
    if cfg.use_attrmean:
        blocks["attrmean"] = attrmean_block(attrs) if attrs.size else np.zeros(2 * d)
    if cfg.use_weighted:
        blocks["weighted"] = weighted_block(prof, attrs) if prof.size \
            else np.zeros(cfg.n_channels * d)
    if cfg.use_size:
        blocks["size"] = _size_block(graph)
    return blocks


def edge_label_vocabulary(graphs) -> tuple[int, ...]:
    """Dataset-wide edge-label vocabulary, in a fixed order.

    Relational channels must be indexed by a vocabulary derived from the whole
    dataset: deriving it per graph would place different bond types at the same
    coordinate in different graphs, silently making the vectors incomparable.
    """
    labs: set[int] = set()
    for g in graphs:
        if g.edge_labels is not None and g.m:
            labs.update(int(v) for v in np.unique(g.edge_labels))
    return tuple(sorted(labs))


#: Fields of :class:`SeedsConfig` that the node entropy profiles actually depend
#: on.  Everything else in the configuration affects only how the blocks are
#: assembled from those profiles, which is cheap.
PROFILE_FIELDS = ("radii", "channels", "max_region", "use_edge_labels")


def profile_key(cfg: SeedsConfig) -> dict:
    """The part of a configuration that determines the entropy profiles."""
    return {k: getattr(cfg, k) for k in PROFILE_FIELDS}


def seeds_profiles(graphs, cfg: SeedsConfig) -> list[dict]:
    """Node entropy profiles for a dataset, one entry per graph.

    This is the expensive stage: one eigendecomposition per (vertex, radius) for
    the von Neumann channel.  It depends only on the graphs and on
    :data:`PROFILE_FIELDS`, so a single computation serves every configuration in
    a grid that varies the number of strata, the quantile count, the attribute
    scaling or the active blocks -- which would otherwise repeat identical
    eigendecompositions once per grid point.
    """
    vocab = edge_label_vocabulary(graphs) if cfg.use_edge_labels else ()
    out = []
    for g in graphs:
        prof, _ = node_entropy_profiles(g, cfg)
        rel = {}
        if cfg.use_edge_labels and vocab and g.m:
            for lab in vocab:
                rel[int(lab)], _ = node_entropy_profiles(
                    g, cfg, adj=g.adj_for_edge_label(int(lab)))
        out.append({"base": prof, "rel": rel})
    return out


def build_seeds(graphs, feats, cfg: SeedsConfig,
                profiles: list[dict] | None = None) -> dict[str, np.ndarray]:
    """Stack SEEDS blocks over a dataset: ``{block: (n_graphs, dim)}``.

    Depends only on ``(graphs, feats, cfg)``, never on labels or on the split, so
    it is computed once and cached.  ``profiles`` optionally supplies the output
    of :func:`seeds_profiles` for a configuration with the same
    :data:`PROFILE_FIELDS`; the result is identical either way.
    """
    vocab = edge_label_vocabulary(graphs) if cfg.use_edge_labels else ()
    if profiles is None:
        per = [seeds_features(g, f, cfg, vocab) for g, f in zip(graphs, feats)]
    else:
        if len(profiles) != len(graphs):
            raise ValueError("profiles and graphs have different lengths")
        per = [seeds_features(g, f, cfg, vocab, prof=p["base"], rel_profs=p["rel"])
               for g, f, p in zip(graphs, feats, profiles)]
    names = list(per[0])
    widths = {b: max(len(p[b]) for p in per) for b in names}
    out: dict[str, np.ndarray] = {}
    for b in names:
        mat = np.zeros((len(per), widths[b]))
        for i, p in enumerate(per):
            mat[i, : len(p[b])] = p[b]
        out[b] = mat
    return out


def heads_embedding_from_profile(prof: np.ndarray, attrs: np.ndarray,
                                 channel: int, top_m: int) -> np.ndarray:
    """Reference implementation of the top-``M`` weighted-aggregate descriptor,
    used by the test suite to verify the containment claim of Remark
    ``containment``: that descriptor is recoverable from the same node scores
    SEEDS computes, and is retained here for the comparative experiments."""
    if prof.size == 0:
        return np.zeros(attrs.shape[1])
    s = prof[:, channel]
    m = int(min(top_m, s.size))
    idx = np.sort(np.argsort(-s, kind="stable")[:m])
    return s[idx] @ attrs[idx]
