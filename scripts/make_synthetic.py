"""Controlled datasets that isolate specific capabilities of a graph kernel.

Standard benchmarks confound everything: size, node composition, topology and
their interaction all vary together, so a win says little about *which* mechanism
did the work.  These generators fix everything except one factor.

``cycle``
    All graphs are random ``d``-regular, so 1-WL assigns every node the same
    colour forever and every WL-based kernel is blind by construction.  The class
    is the triangle count (below/above the median of the pool).  A method solves
    this only if it counts cycles.

``attributed_cycle``
    Harder, and the one that separates cycle counting from *attributed* cycle
    counting.  Every graph is random ``d``-regular with the *same* multiset of
    node attributes, so the degree sequence, the plain triangle count and the
    attribute distribution are all uninformative.  In class 1 the largest
    attribute values sit on the nodes that participate in the most triangles; in
    class 0 the same values are placed at random.  Only the *coupling* between
    attributes and cycles carries the label.

``assortativity``
    Every graph is random ``d``-regular with the same attribute multiset; in
    class 1 attributes are arranged so that neighbours have similar values, in
    class 0 they are placed at random.  Solvable by attribute--neighbourhood
    covariance, and not by cycle counts.

Each generator returns graphs plus labels, and writes them in the same TU-style
container the rest of the pipeline consumes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seeds.data import AttrGraph  # noqa: E402
from seeds.utils import get_logger, set_seed  # noqa: E402

LOG = get_logger("synth")


def random_regular(n: int, d: int, rng: np.random.Generator, swaps: int | None = None):
    """Random ``d``-regular simple graph by double-edge swaps.

    The configuration model with rejection has vanishing acceptance probability
    already at ``n=24, d=4``, so we instead start from the deterministic
    circulant :math:`C_n(1,\\dots,d/2)` -- which is ``d``-regular by construction
    -- and run a double-edge-swap Markov chain.  The swap move
    ``{a,b},{c,d} -> {a,c},{b,d}`` preserves every degree exactly, and the chain
    is the standard uniform sampler on the space of labelled ``d``-regular simple
    graphs.  Returns an ``(m, 2)`` edge array with ``m = nd/2``.
    """
    if (n * d) % 2 or d >= n:
        raise ValueError(f"no {d}-regular simple graph on {n} nodes")
    if d % 2:
        raise ValueError("this generator implements even degrees only")
    edges = set()
    for k in range(1, d // 2 + 1):                # circulant seed
        for u in range(n):
            v = (u + k) % n
            edges.add((min(u, v), max(u, v)))
    m = n * d // 2
    assert len(edges) == m, (len(edges), m)
    swaps = 20 * m if swaps is None else swaps
    elist = list(edges)
    for _ in range(swaps):
        i, j = rng.integers(0, m, 2)
        if i == j:
            continue
        old1, old2 = elist[i], elist[j]
        a, b = old1
        c, e = old2
        if rng.random() < 0.5:                    # both pairings, for irreducibility
            c, e = e, c
        if len({a, b, c, e}) < 4:
            continue
        n1 = (min(a, c), max(a, c))
        n2 = (min(b, e), max(b, e))
        if n1 in edges or n2 in edges:            # would create a multi-edge
            continue
        edges.discard(old1); edges.discard(old2)
        edges.add(n1); edges.add(n2)
        elist[i] = n1
        elist[j] = n2
    out = np.array(sorted(edges), dtype=np.int64)
    deg = np.bincount(out.ravel(), minlength=n)
    assert out.shape[0] == m and np.all(deg == d), "swap chain broke regularity"
    return out


def triangle_participation(n: int, edges: np.ndarray) -> np.ndarray:
    """Number of triangles each node belongs to."""
    a = np.zeros((n, n))
    a[edges[:, 0], edges[:, 1]] = 1.0
    a[edges[:, 1], edges[:, 0]] = 1.0
    return np.diag(a @ a @ a) / 2.0


def gen_cycle(n_graphs=300, n=24, d=4, seed=0):
    """Class = triangle count above/below the pool median.  No attributes."""
    rng = np.random.default_rng(seed)
    graphs, tri = [], []
    for _ in range(n_graphs):
        e = random_regular(n, d, rng)
        graphs.append(e)
        tri.append(triangle_participation(n, e).sum() / 3.0)
    tri = np.asarray(tri)
    med = np.median(tri)
    keep = np.abs(tri - med) > 1e-9          # drop exact ties, which are ambiguous
    out, y = [], []
    for e, t, k in zip(graphs, tri, keep):
        if not k:
            continue
        out.append(AttrGraph(n=n, edges=e, y=int(t > med),
                             node_labels=np.zeros(n, dtype=np.int64)))
        y.append(int(t > med))
    return out, np.asarray(y)


def gen_attributed_cycle(n_graphs=300, n=24, d=4, seed=0):
    """Attribute--cycle coupling, with every even-order confound removed *by
    symmetry* rather than merely made small.

    A first attempt placed the attributes by triangle rank in one class and at
    random in the other.  The design check rejected it: because high-triangle
    nodes are adjacent to one another, that placement also raises the attribute
    assortativity :math:`x^\\top A x`, which separated the classes at AUC 0.95.
    A covariance-based method could therefore have passed the test without ever
    counting an attributed cycle.

    The construction below removes that escape route exactly.  Fix a *symmetric*
    value multiset :math:`v = \\{\\pm u_1,\\dots,\\pm u_{n/2}\\}`, so that
    :math:`-v` is a permutation of :math:`v` and :math:`\\sum_i v_i = 0`.  Draw a
    fresh random ``d``-regular graph for every instance.  In class 1 place the
    values in increasing order of triangle participation (which maximises
    :math:`\\operatorname{tr}(D_x A^3)` by the rearrangement inequality); in
    class 0 place them in decreasing order, which by symmetry of the multiset is
    exactly the sign-flipped vector :math:`-x`.

    Consequences, all exact rather than approximate:

    * both classes use the identical attribute multiset, hence identical mean,
      variance and every other attribute-only statistic;
    * the graphs are i.i.d. from one distribution in both classes, so every
      attribute-free statistic is identically distributed;
    * the class-0 law is the class-1 law composed with :math:`x \\mapsto -x`.
      Any feature map that is **even** in the attributes therefore has the same
      class-conditional distribution in both classes, and no classifier built on
      it can exceed chance;
    * :math:`\\operatorname{tr}(D_x A^k) = \\sum_i x_i (A^k)_{ii}`, the
      attributed closed-walk count, flips sign and separates the classes.

    Because the graphs are regular, the attribute mean after any propagation is
    :math:`\\mathbf{1}^\\top S^h x = \\mathbf{1}^\\top x = 0` in both classes, so
    the one odd statistic a mean-pooling readout could use vanishes as well.
    """
    if n % 2:
        raise ValueError("n must be even so the value multiset can be symmetric")
    rng = np.random.default_rng(seed)
    half = np.sort(np.abs(rng.normal(size=n // 2)) + 0.25)
    values = np.sort(np.concatenate([half, -half]))   # symmetric, zero-sum
    out, y = [], []
    for i in range(n_graphs):
        e = random_regular(n, d, rng)
        a = np.zeros((n, n))
        a[e[:, 0], e[:, 1]] = 1.0
        a[e[:, 1], e[:, 0]] = 1.0
        attrs = _place_attributes(a, values, rng)
        cls = i % 2
        if cls == 0:
            attrs = -attrs
        out.append(AttrGraph(n=n, edges=e, y=cls,
                             node_labels=np.zeros(n, dtype=np.int64),
                             node_attrs=attrs.reshape(-1, 1)))
        y.append(cls)
    return out, np.asarray(y)


def _odd_tree_stats(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The degree-three tree-homomorphism densities that are *odd* in ``x``.

    Even-degree statistics need no control: they are invariant under
    :math:`x\\mapsto-x` and are therefore matched between the two classes
    automatically.  Odd ones are negated, so they separate the classes unless
    they are driven to zero, and each of them is a homomorphism density of a
    *tree*, hence computable by 1-WL.  Suppressing them is what makes the
    remaining signal genuinely cycle-dependent.
    """
    ax = a @ x
    return np.array([x @ (ax**2), (ax**3).sum(), (x**2) @ ax])


def _place_attributes(a, values, rng, iters=4000, lam=8.0):
    """Assign ``values`` to nodes so that the attributed triangle count is large
    while every odd tree statistic stays near zero.

    Simulated annealing over permutations.  The reward is
    :math:`\\operatorname{tr}(D_xA^3)=\\sum_i x_i (A^3)_{ii}`, normalised by its
    rearrangement-inequality maximum so that the trade-off constant ``lam`` has
    a scale-free meaning; the penalty is the squared norm of the odd tree
    statistics, each divided by its own scale.
    """
    n = a.shape[0]
    c3 = np.diag(a @ a @ a)
    best_possible = float(np.sort(c3) @ np.sort(values))
    if abs(best_possible) < 1e-12:                    # triangle-free: nothing to encode
        best_possible = 1.0
    x = values[rng.permutation(n)]
    scale = np.maximum(np.abs(_odd_tree_stats(a, x)), 1e-6) * 3.0

    def obj(v):
        return v @ c3 / best_possible - lam * float(
            np.sum((_odd_tree_stats(a, v) / scale) ** 2)
        )

    cur = obj(x)
    for it in range(iters):
        temp = 0.25 * (1.0 - it / iters) ** 2 + 1e-4
        u, w = rng.integers(0, n, 2)
        if x[u] == x[w]:
            continue
        x[[u, w]] = x[[w, u]]
        new = obj(x)
        if new >= cur or rng.random() < np.exp((new - cur) / temp):
            cur = new
        else:
            x[[u, w]] = x[[w, u]]
    return x


def gen_assortativity(n_graphs=300, n=24, d=4, seed=0):
    """Same graphs and attribute multiset; class 1 arranges attributes so that
    neighbours are similar (high attribute assortativity)."""
    rng = np.random.default_rng(seed)
    values = np.sort(rng.normal(size=n))
    out, y = [], []
    for i in range(n_graphs):
        e = random_regular(n, d, rng)
        cls = i % 2
        attrs = values[rng.permutation(n)]
        if cls == 1:
            # greedy smoothing: repeatedly swap a pair if it raises assortativity
            a = np.zeros((n, n))
            a[e[:, 0], e[:, 1]] = 1.0
            a[e[:, 1], e[:, 0]] = 1.0
            for _ in range(400):
                u, v = rng.integers(0, n, 2)
                if u == v:
                    continue
                cur = attrs @ (a @ attrs)
                attrs[[u, v]] = attrs[[v, u]]
                if attrs @ (a @ attrs) < cur:
                    attrs[[u, v]] = attrs[[v, u]]
        out.append(AttrGraph(n=n, edges=e, y=cls,
                             node_labels=np.zeros(n, dtype=np.int64),
                             node_attrs=attrs.reshape(-1, 1)))
        y.append(cls)
    return out, np.asarray(y)


GENERATORS = {"SYN-cycle": gen_cycle,
              "SYN-attrcycle": gen_attributed_cycle,
              "SYN-assort": gen_assortativity}


def write_tu(name: str, graphs, y, root: Path) -> None:
    """Write in the TU plain-text container so the standard loader reads it."""
    folder = root / "synthetic" / name
    folder.mkdir(parents=True, exist_ok=True)
    a_rows, ind, labels, attrs = [], [], [], []
    off = 0
    for gi, g in enumerate(graphs):
        for u, v in g.edges:
            a_rows.append((off + u + 1, off + v + 1))
            a_rows.append((off + v + 1, off + u + 1))
        ind += [gi + 1] * g.n
        labels += list(g.node_labels if g.node_labels is not None else np.zeros(g.n, int))
        if g.node_attrs is not None:
            attrs += [",".join(f"{x:.10g}" for x in row) for row in g.node_attrs]
        off += g.n
    (folder / f"{name}_A.txt").write_text("".join(f"{u}, {v}\n" for u, v in a_rows))
    (folder / f"{name}_graph_indicator.txt").write_text("".join(f"{i}\n" for i in ind))
    (folder / f"{name}_graph_labels.txt").write_text("".join(f"{int(v)}\n" for v in y))
    (folder / f"{name}_node_labels.txt").write_text("".join(f"{int(v)}\n" for v in labels))
    if attrs:
        (folder / f"{name}_node_attributes.txt").write_text("\n".join(attrs) + "\n")
    LOG.info("wrote %s: %d graphs -> %s", name, len(graphs), folder)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-graphs", type=int, default=300)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--degree", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20250817)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "raw",
                    help="datasets are written to <out>/synthetic/<NAME>/")
    args = ap.parse_args()
    set_seed(args.seed)
    for name, gen in GENERATORS.items():
        graphs, y = gen(args.n_graphs, args.n, args.degree, args.seed)
        write_tu(name, graphs, y, args.out)
        print(f"{name}: {len(graphs)} graphs, class balance {np.bincount(y)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
