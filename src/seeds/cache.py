"""Disk cache for the expensive, fold-independent descriptor stage.

Only quantities that depend on ``(dataset, version, configuration)`` and **not**
on the split are cached: HEADS node scores and SEEDS graph measures.  Cache keys
are stable hashes of the configuration dictionary, so a changed configuration
never silently reuses stale descriptors.  Reloading a cache entry is asserted to
be value-identical to recomputation in ``tests/test_no_leakage.py``.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Callable

from .utils import get_logger, stable_hash

LOG = get_logger(__name__)
ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "results" / "cache"


def cached(namespace: str, key: dict, compute: Callable[[], Any], enabled: bool = True) -> Any:
    """Return ``compute()``, memoised on disk under ``namespace``/``hash(key)``."""
    if not enabled:
        return compute()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = stable_hash(key)
    path = CACHE_DIR / f"{namespace}__{h}.pkl"
    if path.exists():
        try:
            with path.open("rb") as fh:
                return pickle.load(fh)
        except Exception:  # corrupt entry -> recompute
            LOG.warning("corrupt cache entry %s, recomputing", path.name)
    value = compute()
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(value, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)  # atomic
    (CACHE_DIR / f"{namespace}__{h}.key.json").write_text(
        __import__("json").dumps(key, indent=2, sort_keys=True, default=str)
    )
    return value
