"""Shared helpers: seeding, logging, hashing, atomic IO, timing."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

LOGGER_NAME = "seeds"
ROOT = Path(__file__).resolve().parents[2]

#: Method-name prefixes of unpublished work by the same authors.  Their result
#: files are never aggregated or tabulated: the comparisons of this repository
#: are against published methods only.
UNPUBLISHED_METHOD_PREFIXES = ("mascot", "hawk", "amet")


def grakel_python() -> str:
    """Interpreter of the separate GraKeL environment (GraKeL needs NumPy 1.x).

    ``$GRAKEL_PYTHON`` if set, else ``.venv-grakel`` created by
    ``reproduce/00_setup.sh``, else ``/opt/grakel-env`` (the machine of the study).
    """
    env = os.environ.get("GRAKEL_PYTHON")
    if env:
        return env
    local = ROOT / ".venv-grakel" / "bin" / "python"
    return str(local) if local.exists() else "/opt/grakel-env/bin/python"


def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        )
        logger.addHandler(h)
        logger.setLevel(os.environ.get("SEEDS_LOGLEVEL", os.environ.get("AMET_LOGLEVEL", "INFO")))
    return logger


def set_seed(seed: int) -> None:
    """Seed every RNG we may touch. Deterministic by construction elsewhere."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # optional dependency
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)
    except Exception:  # pragma: no cover - torch is optional
        pass


def stable_hash(obj: Any) -> str:
    """Deterministic short hash of a JSON-serialisable object (config keys)."""
    payload = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=_json_default))
    tmp.replace(path)


def atomic_write_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(path)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


@dataclass
class Timing:
    """Wall-clock and peak-RSS measurement of a code block."""

    seconds: float = 0.0
    peak_rss_mb: float = 0.0


@contextlib.contextmanager
def timed(label: str = "", logger: logging.Logger | None = None) -> Iterator[Timing]:
    """Context manager measuring wall time and peak RSS delta."""
    try:
        import psutil

        proc = psutil.Process()
        rss0 = proc.memory_info().rss
    except Exception:  # pragma: no cover
        proc, rss0 = None, 0
    t = Timing()
    t0 = time.perf_counter()
    try:
        yield t
    finally:
        t.seconds = time.perf_counter() - t0
        if proc is not None:
            t.peak_rss_mb = max(proc.memory_info().rss, rss0) / 1e6
        if logger is not None and label:
            logger.info("%s: %.3fs (rss %.0f MB)", label, t.seconds, t.peak_rss_mb)


def environment_report() -> dict[str, Any]:
    """Record everything needed to interpret a runtime measurement."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import psutil

        info["total_ram_gb"] = round(psutil.virtual_memory().total / 1e9, 2)
    except Exception:
        pass
    for mod in ("numpy", "scipy", "sklearn", "networkx", "ot", "torch", "torch_geometric"):
        try:
            m = __import__(mod)
            info[f"version_{mod}"] = getattr(m, "__version__", "?")
        except Exception:
            info[f"version_{mod}"] = "absent"
    try:
        out = subprocess.run(
            [grakel_python(), "-c", "import grakel;print(grakel.__version__)"],
            capture_output=True, text=True, timeout=60,
        )
        info["version_grakel"] = out.stdout.strip() or "absent"
    except Exception:
        info["version_grakel"] = "absent"
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    return info
