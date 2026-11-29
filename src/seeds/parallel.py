"""Worker-process helpers for the two stages that dominate large runs.

Both stages here are embarrassingly parallel and both are *pure performance*:
the values they produce are identical whatever the worker count, because each
unit of work is an independent deterministic computation on its own input.  The
worker count is therefore a machine setting and never a scientific one, and no
result file's contents depend on it.

They live in the package rather than in the driver script so that the functions
are importable by qualified name in the worker processes, which is required on
start methods other than ``fork``.

Chunks are interleaved (``items[k::workers]``) rather than contiguous.  Graph
size is heavily skewed and TU-format files are ordered by class and often by
size, so a contiguous split hands one worker every large graph and leaves the
others idle.

Set ``SEEDS_WORKERS`` to override the worker count; the default is the number of
CPUs the process can see.
"""
from __future__ import annotations

import os

import numpy as np

from .seeds import SeedsConfig, seeds_profiles


def n_workers() -> int:
    """Worker count: ``SEEDS_WORKERS`` if set, else the visible CPU count."""
    cpus = os.cpu_count() or 1
    requested = int(os.environ.get("SEEDS_WORKERS", os.environ.get("AMET_WORKERS", "0"))) or cpus
    return max(1, min(requested, cpus))


# --------------------------------------------------------------------------- #
# entropy profiles
# --------------------------------------------------------------------------- #
def _profiles_chunk(args):
    graphs, cfg = args
    return seeds_profiles(graphs, cfg)


def profiles_parallel(graphs, cfg: SeedsConfig, log=None) -> list[dict]:
    """:func:`seeds.seeds.seeds_profiles` spread over worker processes."""
    workers = n_workers()
    if workers == 1 or len(graphs) < 4 * workers:
        return seeds_profiles(graphs, cfg)
    import multiprocessing as mp

    idx = [list(range(k, len(graphs), workers)) for k in range(workers)]
    if log:
        log.info("seeds profiles: %d graphs over %d workers", len(graphs), workers)
    with mp.Pool(workers) as pool:
        parts = pool.map(_profiles_chunk,
                         [([graphs[i] for i in ix], cfg) for ix in idx])
    out: list = [None] * len(graphs)
    for ix, part in zip(idx, parts):
        for pos, prof in zip(ix, part):
            out[pos] = prof
    if any(o is None for o in out):
        raise RuntimeError("profiles_parallel lost a graph")
    return out


# --------------------------------------------------------------------------- #
# transport-baseline distance matrix
# --------------------------------------------------------------------------- #
def _wwl_chunk(args):
    import ot as pot

    embs, pairs = args
    out = []
    for i, j in pairs:
        a = np.ones(embs[i].shape[0]) / embs[i].shape[0]
        b = np.ones(embs[j].shape[0]) / embs[j].shape[0]
        c = np.linalg.norm(embs[i][:, None, :] - embs[j][None, :, :], axis=-1)
        out.append((i, j, float(pot.emd2(a, b, c))))
    return out


def wwl_distances(embs, log=None) -> np.ndarray:
    """Exact 1-Wasserstein distance for every pair of node-embedding clouds."""
    n = len(embs)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    d = np.zeros((n, n))
    workers = n_workers()
    if workers == 1 or len(pairs) < 2000:
        for i, j, v in _wwl_chunk((embs, pairs)):
            d[i, j] = d[j, i] = v
        return d
    import multiprocessing as mp

    chunks = [pairs[k::workers] for k in range(workers)]
    if log:
        log.info("wwl: %d pairs over %d workers", len(pairs), workers)
    with mp.Pool(workers) as pool:
        for res in pool.imap_unordered(_wwl_chunk, [(embs, c) for c in chunks]):
            for i, j, v in res:
                d[i, j] = d[j, i] = v
    return d
