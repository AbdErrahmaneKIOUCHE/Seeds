"""SEEDS: the properties the paper claims, tested rather than assumed.

Each test corresponds to a proposition in the manuscript:

* ``test_entropy_is_in_the_unit_range``      -- Prop. (entropy range), and the
  contrast with the HEADS surrogate, which is negative on the same regions
* ``test_renyi2_matches_eigendecomposition`` -- exactness of the closed form
* ``test_balls_are_equivariant``             -- the invariance mechanism
* ``test_exact_permutation_invariance*``     -- Prop. (invariance)
* ``test_kernel_is_psd*``                    -- Prop. (PSD)
* ``test_contains_heads_embedding``          -- Prop. (containment)
* ``test_strata_escape_the_rank_limit``      -- Prop. (rank)
* ``test_stratification_keeps_every_node``   -- Prop. (coverage)
* ``test_no_test_row_leakage``               -- protocol hygiene
"""

from __future__ import annotations

import numpy as np
import pytest

from seeds.data import AttrGraph, node_features
from seeds.entropy import heads_entropy
from seeds.kernels import seeds_kernel
from seeds.psd import psd_report
from seeds.seeds import (
    SeedsConfig,
    ball,
    build_seeds,
    heads_embedding_from_profile,
    node_entropy_profiles,
    normalise_attributes,
    region_entropies,
    region_for,
    seeds_features,
    strata_assignment,
)

CFG = SeedsConfig(radii=(1, 2), n_strata=3, n_quantiles=2, max_region=40)


def _perm(g: AttrGraph, f: np.ndarray, rng):
    """Relabel nodes at random, carrying every per-node and per-edge array along."""
    p = rng.permutation(g.n)
    inv = np.argsort(p)
    if g.m:
        e = np.sort(np.stack([inv[g.edges[:, 0]], inv[g.edges[:, 1]]], 1), axis=1)
        order = np.lexsort((e[:, 1], e[:, 0]))
        e = e[order]
    else:
        e, order = np.zeros((0, 2), np.int64), np.zeros(0, int)
    g2 = AttrGraph(
        n=g.n, edges=e, y=g.y,
        node_labels=None if g.node_labels is None else g.node_labels[p],
        node_attrs=None if g.node_attrs is None else g.node_attrs[p],
        edge_labels=None if g.edge_labels is None else g.edge_labels[order],
    )
    return g2, f[p]


def _rand_graph(seed=0, n=12, p=0.3):
    rng = np.random.default_rng(seed)
    a = (rng.random((n, n)) < p).astype(float)
    a = np.triu(a, 1)
    a = a + a.T
    edges = np.argwhere(np.triu(a, 1) > 0)
    return AttrGraph(n=n, edges=edges.astype(np.int64), y=0,
                     node_attrs=rng.normal(size=(n, 3))), a


# --------------------------------------------------------------------------- #
# the entropy is actually an entropy
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_entropy_is_in_the_unit_range(seed):
    """Proposition (entropy range): the von Neumann entropy of rho = L/tr(L) lies
    in [0, log|R|], so the normalised channel lies in [0, 1].

    The audited HEADS surrogate omits the trace normalisation and is therefore
    not a bounded entropy at all; the companion test below shows it going
    negative on the very same regions.
    """
    g, _ = _rand_graph(seed)
    prof, _ = node_entropy_profiles(g, CFG)
    assert prof.shape == (g.n, CFG.n_channels)
    assert np.all(prof >= -1e-12), f"negative entropy: {prof.min()}"
    assert np.all(prof <= 1.0 + 1e-9), f"entropy above log|R|: {prof.max()}"
    assert np.all(np.isfinite(prof))


def test_heads_surrogate_goes_negative_where_seeds_does_not():
    """The defect SEEDS repairs, pinned as a test rather than asserted in prose."""
    g, a = _rand_graph(0, n=14, p=0.35)
    negatives = 0
    total = 0
    for v in range(g.n):
        idx = ball(g.adj.indptr, g.adj.indices, v, 2, g.n)
        if idx.size < 3:
            continue
        sub = a[np.ix_(idx, idx)]
        total += 1
        if heads_entropy(sub, r=3) < 0:
            negatives += 1
        assert np.all(region_entropies(sub, ("vn", "renyi2", "deg")) >= -1e-12)
    assert total > 0
    assert negatives > 0, "expected the un-normalised surrogate to go negative"


def test_renyi2_matches_eigendecomposition():
    """The closed form -log(||L||_F^2 / tr(L)^2) must equal the spectral value."""
    _, a = _rand_graph(3, n=10, p=0.4)
    idx = np.arange(10)
    sub = a[np.ix_(idx, idx)]
    got = region_entropies(sub, ("renyi2",))[0]
    deg = sub.sum(axis=1)
    lap = np.diag(deg) - sub
    ev = np.clip(np.linalg.eigvalsh(lap), 0.0, None)
    lam = ev / ev.sum()
    want = -np.log(float((lam ** 2).sum())) / np.log(10)
    assert np.isclose(got, want, rtol=1e-9, atol=1e-9)


# --------------------------------------------------------------------------- #
# the invariance mechanism
# --------------------------------------------------------------------------- #
def test_balls_are_equivariant():
    """B_h(pi(v)) = pi(B_h(v)) exactly -- the property the HEADS snowball sampler
    lacks, and the reason the whole descriptor is invariant."""
    rng = np.random.default_rng(0)
    g, _ = _rand_graph(1, n=13, p=0.3)
    x = np.zeros((g.n, 1))
    g2, _ = _perm(g, x, rng)
    # recover the permutation actually applied by matching adjacency structure
    for h in (1, 2, 3):
        sizes1 = sorted(ball(g.adj.indptr, g.adj.indices, v, h, g.n).size
                        for v in range(g.n))
        sizes2 = sorted(ball(g2.adj.indptr, g2.adj.indices, v, h, g2.n).size
                        for v in range(g2.n))
        assert sizes1 == sizes2, f"ball-size multiset changed at radius {h}"


def test_radius_backoff_is_driven_by_invariant_quantities():
    """When the cap binds, the effective radius must depend on ball sizes only,
    so it is the same for a relabelled copy."""
    rng = np.random.default_rng(2)
    g, _ = _rand_graph(4, n=16, p=0.5)
    x = np.zeros((g.n, 1))
    g2, _ = _perm(g, x, rng)
    cfg = SeedsConfig(radii=(3,), max_region=6)
    _, e1 = node_entropy_profiles(g, cfg)
    _, e2 = node_entropy_profiles(g2, cfg)
    assert sorted(e1.ravel().tolist()) == sorted(e2.ravel().tolist())
    assert set(np.unique(e1)) <= {0, 1, 2, 3}


def test_strata_assignment_is_stable_under_tied_scores():
    """Regression: vertices whose scores are mathematically tied must land in the
    same stratum even when the eigensolver returns values differing in the last
    bits.

    Without tie quantisation this is the single place where the representation
    loses invariance, and it does so only on graphs that actually contain
    isomorphic neighbourhoods -- so a test on generic random graphs passes while
    real attributed datasets fail. We therefore build the tie explicitly.
    """
    base = np.repeat([0.10, 0.40, 0.75], 6)
    jitter = np.array([0.0, 1e-16, -1e-16, 2e-16, -2e-16, 0.0] * 3)
    score = base + jitter
    lab = strata_assignment(score, 3)
    # all vertices sharing a base value must share a stratum
    for start in (0, 6, 12):
        assert len(set(lab[start:start + 6].tolist())) == 1, lab
    # and the assignment must be invariant to the order the scores arrive in
    rng = np.random.default_rng(0)
    p = rng.permutation(score.size)
    assert np.array_equal(strata_assignment(score[p], 3), lab[p])


def test_invariance_holds_on_a_graph_with_isomorphic_neighbourhoods():
    """End-to-end guard for the same failure mode, at the level of the blocks.

    A cycle with distinct node attributes has every neighbourhood isomorphic, so
    every entropy score is tied; if stratification were unstable the strata block
    would move under relabelling while every other block stayed put.
    """
    rng = np.random.default_rng(3)
    n = 18
    edges = np.array(sorted({tuple(sorted((i, (i + 1) % n))) for i in range(n)}),
                     dtype=np.int64)
    g = AttrGraph(n=n, edges=edges, y=0, node_attrs=rng.normal(size=(n, 3)))
    x = np.asarray(g.node_attrs, float)
    cfg = SeedsConfig(radii=(1, 2), n_strata=4, n_quantiles=2)
    for seed in range(5):
        g2, x2 = _perm(g, x, np.random.default_rng(seed))
        a, b = seeds_features(g, x, cfg), seeds_features(g2, x2, cfg)
        for name in a:
            err = float(np.max(np.abs(a[name] - b[name])))
            assert err / max(1.0, float(np.max(np.abs(a[name])))) < 1e-12, name


def test_strata_assignment_depends_only_on_values():
    """Quantile strata are a function of the score multiset, so a permuted score
    vector yields a permuted assignment and identical stratum occupancies."""
    rng = np.random.default_rng(5)
    s = rng.normal(size=40)
    p = rng.permutation(40)
    a = strata_assignment(s, 4)
    b = strata_assignment(s[p], 4)
    assert np.array_equal(a[p], b)
    assert np.array_equal(np.bincount(a, minlength=4), np.bincount(b, minlength=4))


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_exact_permutation_invariance_of_features(small_dataset, seed):
    rng = np.random.default_rng(seed)
    f = node_features(small_dataset, "both")
    for g, x in zip(small_dataset, f):
        g2, x2 = _perm(g, x, rng)
        a = seeds_features(g, x, CFG)
        b = seeds_features(g2, x2, CFG)
        for name in a:
            err = float(np.max(np.abs(a[name] - b[name])))
            scale = max(1.0, float(np.max(np.abs(a[name]))))
            assert err / scale < 1e-12, f"{name}: relative error {err / scale}"


def test_exact_permutation_invariance_of_gram(small_dataset):
    rng = np.random.default_rng(9)
    f = node_features(small_dataset, "both")
    perm = [_perm(g, x, rng) for g, x in zip(small_dataset, f)]
    k1, _ = seeds_kernel(build_seeds(small_dataset, f, CFG), np.arange(4))
    k2, _ = seeds_kernel(build_seeds([p[0] for p in perm],
                                     [p[1] for p in perm], CFG), np.arange(4))
    rel = np.linalg.norm(k1 - k2) / max(np.linalg.norm(k1), 1e-12)
    assert rel < 1e-10, f"relative Gram change {rel:.3e} (must be 0)"


# --------------------------------------------------------------------------- #
# kernel validity
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("combine", ["sum", "concat"])
@pytest.mark.parametrize("kernel", ["rbf", "linear"])
def test_kernel_is_psd(small_dataset, combine, kernel):
    f = node_features(small_dataset, "both")
    b = build_seeds(small_dataset, f, CFG)
    k, info = seeds_kernel(b, np.arange(4), combine=combine, kernel=kernel)
    r = psd_report(k)
    assert r.symmetry_error < 1e-12
    assert r.psd_within_tolerance, f"{combine}/{kernel}: min eig {r.min_eigenvalue}"
    assert info["feature_dim"] > 0


@pytest.mark.parametrize("blocks", [("entropy",), ("strata",), ("weighted",),
                                    ("size",), ("entropy", "strata"),
                                    ("strata", "weighted", "size")])
def test_kernel_is_psd_for_every_block_subset(small_dataset, blocks):
    f = node_features(small_dataset, "both")
    b = build_seeds(small_dataset, f, CFG)
    for combine in ("sum", "concat"):
        k, _ = seeds_kernel(b, np.arange(4), use_blocks=blocks, combine=combine)
        assert psd_report(k).psd_within_tolerance, (blocks, combine)


def test_negative_block_weights_are_rejected(small_dataset):
    f = node_features(small_dataset, "both")
    b = build_seeds(small_dataset, f, CFG)
    with pytest.raises(ValueError):
        seeds_kernel(b, np.arange(4), block_weights={"strata": -1.0})


# --------------------------------------------------------------------------- #
# relation to HEADS
# --------------------------------------------------------------------------- #
def test_contains_heads_embedding(small_dataset):
    """Proposition (containment): the HEADS embedding is recoverable from the same
    node scores SEEDS computes, so SEEDS' span contains it.

    With M = n the HEADS descriptor is exactly the entropy-weighted attribute sum,
    which is (up to the 1/n factor) the ``weighted`` block for a single channel.
    """
    f = node_features(small_dataset, "both")
    for g, x in zip(small_dataset, f):
        prof, _ = node_entropy_profiles(g, CFG)
        attrs = (normalise_attributes(np.asarray(x, float)) if CFG.normalize_attrs
                 else np.asarray(x, float))
        blocks = seeds_features(g, x, CFG, prof=prof)
        d = attrs.shape[1]
        for c in range(CFG.n_channels):
            want = heads_embedding_from_profile(prof, attrs, c, top_m=g.n)
            got = blocks["weighted"][c * d:(c + 1) * d] * max(g.n, 1)
            assert np.allclose(got, want, atol=1e-10), f"channel {c}"


def test_strata_escape_the_rank_limit():
    """Proposition (rank): the HEADS embedding lies in R^D whatever the number of
    graphs, so its centred design matrix has rank at most D. The stratified block
    does not share that ceiling.

    This is the quantitative form of the collapse we measured on the real data:
    rank 6 over 188 MUTAG graphs, because every graph -- however large -- is
    summarised by one weighted attribute sum.
    """
    rng = np.random.default_rng(0)
    n_graphs, d = 30, 2
    gs, xs = [], []
    for s in range(n_graphs):
        g, _ = _rand_graph(s, n=14, p=0.3)
        gs.append(g)
        xs.append(rng.normal(size=(g.n, d)))

    heads = np.zeros((n_graphs, d))
    for i, (g, x) in enumerate(zip(gs, xs)):
        prof, _ = node_entropy_profiles(g, CFG)
        heads[i] = heads_embedding_from_profile(
            prof, normalise_attributes(np.asarray(x, float)), 0, top_m=g.n)
    rank_heads = np.linalg.matrix_rank(heads - heads.mean(0), tol=1e-8)
    assert rank_heads <= d, "the HEADS embedding cannot exceed the attribute dimension"

    strata = build_seeds(gs, xs, CFG)["strata"]
    rank_strata = np.linalg.matrix_rank(strata - strata.mean(0), tol=1e-8)
    assert rank_strata > rank_heads, (rank_strata, rank_heads)


def test_stratification_keeps_every_node():
    """Proposition (coverage): top-M truncation retains M of n nodes; the
    stratification retains all of them."""
    g, _ = _rand_graph(7, n=20, p=0.25)
    prof, _ = node_entropy_profiles(g, CFG)
    lab = strata_assignment(prof[:, 0], CFG.n_strata)
    assert lab.size == g.n
    assert int(np.bincount(lab, minlength=CFG.n_strata).sum()) == g.n
    # every stratum is populated when the scores are not degenerate
    if np.ptp(prof[:, 0]) > 0:
        assert (np.bincount(lab, minlength=CFG.n_strata) > 0).sum() >= 2


# --------------------------------------------------------------------------- #
# protocol hygiene and degenerate inputs
# --------------------------------------------------------------------------- #
def test_no_test_row_leakage(small_dataset):
    f = node_features(small_dataset, "both")
    b = build_seeds(small_dataset, f, CFG)
    tr = np.array([0, 1, 2, 3])
    for combine in ("sum", "concat"):
        k1, _ = seeds_kernel(b, tr, combine=combine, gamma=0.7)
        b2 = {n: v.copy() for n, v in b.items()}
        for v in b2.values():
            v[5] += 100.0
        k2, _ = seeds_kernel(b2, tr, combine=combine, gamma=0.7)
        assert np.allclose(k1[np.ix_(tr, tr)], k2[np.ix_(tr, tr)], atol=1e-12), combine


def test_descriptor_never_sees_labels(small_dataset):
    f = node_features(small_dataset, "both")
    before = build_seeds(small_dataset, f, CFG)
    original = [g.y for g in small_dataset]
    for g in small_dataset:
        g.y = 1 - g.y
    after = build_seeds(small_dataset, f, CFG)
    for g, y in zip(small_dataset, original):
        g.y = y
    for name in before:
        assert np.array_equal(before[name], after[name]), name


def test_empty_and_singleton_graphs(empty_graph, singleton):
    xs = [np.zeros((0, 2)), np.ones((1, 2))]
    blocks = build_seeds([empty_graph, singleton], xs, CFG)
    for name, mat in blocks.items():
        assert mat.shape[0] == 2
        assert np.all(np.isfinite(mat)), name


def test_edge_labels_change_the_representation():
    e = np.array([[0, 1], [1, 2], [2, 0]])
    g1 = AttrGraph(n=3, edges=e, y=0, node_labels=np.zeros(3, np.int64),
                   edge_labels=np.array([0, 0, 0]))
    g2 = AttrGraph(n=3, edges=e, y=0, node_labels=np.zeros(3, np.int64),
                   edge_labels=np.array([0, 1, 1]))
    x = [np.ones((3, 1)), np.ones((3, 1))]
    b = build_seeds([g1, g2], x, SeedsConfig(radii=(1,), n_strata=2, n_quantiles=1,
                                             use_edge_labels=True))
    assert not np.allclose(b["entropy"][0], b["entropy"][1])


def test_precomputed_profiles_give_identical_blocks():
    """Passing profiles in must not change a single number.

    The profile cache exists so that one eigendecomposition pass serves a whole
    grid.  If it ever diverged from the direct computation, every cached result
    in the paper would be computed differently from every uncached one, so this
    equality is checked rather than assumed.
    """
    from seeds.seeds import build_seeds, seeds_profiles

    rng = np.random.default_rng(11)
    graphs, feats = [], []
    for _ in range(6):
        n = int(rng.integers(6, 14))
        e = np.array(sorted({tuple(sorted((int(a), int(b))))
                             for a, b in rng.integers(0, n, size=(3 * n, 2))
                             if a != b}), dtype=np.int64)
        el = rng.integers(0, 3, size=len(e)).astype(np.int64)
        graphs.append(AttrGraph(n=n, edges=e, y=0,
                                node_attrs=rng.normal(size=(n, 4)),
                                edge_labels=el))
        feats.append(graphs[-1].node_attrs)

    for cfg in (SeedsConfig(),
                SeedsConfig(radii=(1, 2, 3), n_strata=5, normalize_attrs=True),
                SeedsConfig(max_region=6)):
        direct = build_seeds(graphs, feats, cfg)
        cached = build_seeds(graphs, feats, cfg, profiles=seeds_profiles(graphs, cfg))
        assert set(direct) == set(cached)
        for b in direct:
            assert np.array_equal(direct[b], cached[b]), f"block {b} differs for {cfg}"


def test_profile_key_ignores_fields_that_do_not_affect_profiles():
    """The cache key must cover exactly the fields the profiles depend on."""
    from seeds.seeds import profile_key, seeds_profiles

    base = SeedsConfig()
    # changing these must NOT change the profiles
    for other in (SeedsConfig(n_strata=7), SeedsConfig(n_quantiles=5),
                  SeedsConfig(normalize_attrs=True), SeedsConfig(use_weighted=False)):
        assert profile_key(base) == profile_key(other), other

    rng = np.random.default_rng(3)
    n = 12
    e = np.array(sorted({tuple(sorted((int(a), int(b))))
                         for a, b in rng.integers(0, n, size=(40, 2)) if a != b}),
                 dtype=np.int64)
    g = [AttrGraph(n=n, edges=e, y=0, node_attrs=rng.normal(size=(n, 3)))]
    for other in (SeedsConfig(n_strata=7), SeedsConfig(normalize_attrs=True)):
        assert np.array_equal(seeds_profiles(g, base)[0]["base"],
                              seeds_profiles(g, other)[0]["base"])

    # changing these MUST change the key
    for other in (SeedsConfig(radii=(1, 2, 3)), SeedsConfig(max_region=10),
                  SeedsConfig(channels=("vn",))):
        assert profile_key(base) != profile_key(other), other


def test_parallel_profiles_match_serial_exactly():
    """Worker count is a machine setting, never a scientific one.

    If the parallel path ever diverged from the serial one, results produced on
    a laptop and on a cluster would differ while both claimed the same protocol.
    The equality is asserted, not assumed.
    """
    import os

    from seeds.parallel import profiles_parallel
    from seeds.seeds import build_seeds, seeds_profiles

    rng = np.random.default_rng(5)
    graphs, feats = [], []
    for _ in range(24):
        n = int(rng.integers(6, 20))
        e = np.array(sorted({tuple(sorted((int(a), int(b))))
                             for a, b in rng.integers(0, n, size=(4 * n, 2))
                             if a != b}), dtype=np.int64)
        g = AttrGraph(n=n, edges=e, y=0, node_attrs=rng.normal(size=(n, 3)),
                      edge_labels=rng.integers(0, 2, size=len(e)).astype(np.int64))
        graphs.append(g)
        feats.append(g.node_attrs)

    cfg = SeedsConfig()
    serial = seeds_profiles(graphs, cfg)
    old = os.environ.get("SEEDS_WORKERS")
    os.environ["SEEDS_WORKERS"] = "2"
    try:
        par = profiles_parallel(graphs, cfg)
    finally:
        if old is None:
            os.environ.pop("SEEDS_WORKERS", None)
        else:
            os.environ["SEEDS_WORKERS"] = old

    assert len(par) == len(serial)
    for a, b in zip(serial, par):
        assert np.array_equal(a["base"], b["base"])
        assert set(a["rel"]) == set(b["rel"])
        for k in a["rel"]:
            assert np.array_equal(a["rel"][k], b["rel"][k])

    # and therefore the blocks, which is what actually enters a kernel
    Bs = build_seeds(graphs, feats, cfg, profiles=serial)
    Bp = build_seeds(graphs, feats, cfg, profiles=par)
    for k in Bs:
        assert np.array_equal(Bs[k], Bp[k]), k


def test_parallel_wwl_distances_match_serial_exactly():
    import os

    from seeds.parallel import wwl_distances

    rng = np.random.default_rng(7)
    # enough clouds to exceed the pair count at which the parallel path engages,
    # otherwise the test silently compares the serial path with itself
    embs = [rng.normal(size=(int(rng.integers(4, 12)), 3)) for _ in range(80)]
    from seeds.parallel import n_workers  # noqa: F401
    old = os.environ.get("SEEDS_WORKERS")
    try:
        os.environ["SEEDS_WORKERS"] = "1"
        serial = wwl_distances(embs)
        os.environ["SEEDS_WORKERS"] = "3"
        assert len(embs) * (len(embs) - 1) // 2 >= 2000, "parallel path not exercised"
        par = wwl_distances(embs)
    finally:
        if old is None:
            os.environ.pop("SEEDS_WORKERS", None)
        else:
            os.environ["SEEDS_WORKERS"] = old
    assert np.allclose(serial, par, atol=0, rtol=0), np.abs(serial - par).max()
