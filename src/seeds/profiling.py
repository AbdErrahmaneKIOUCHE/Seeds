"""Wall-clock and memory profiling helpers used by the experiment drivers.

Timings are only meaningful next to the environment that produced them, so every
measurement is returned together with the machine record from
:func:`seeds.utils.environment_report`.
"""

from __future__ import annotations

import resource
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from .utils import environment_report, get_logger

LOG = get_logger(__name__)


@dataclass
class Measurement:
    """One profiled call."""

    label: str
    seconds: float = 0.0
    peak_rss_mb: float = 0.0
    delta_rss_mb: float = 0.0
    environment: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"label": self.label, "seconds": self.seconds,
                "peak_rss_mb": self.peak_rss_mb, "delta_rss_mb": self.delta_rss_mb,
                "environment": self.environment}


def _rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / 1e6
    except Exception:  # pragma: no cover
        return 0.0


def _peak_rss_mb() -> float:
    """Process high-water mark (``ru_maxrss`` is KiB on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


@contextmanager
def profile(label: str, record_env: bool = False) -> Iterator[Measurement]:
    """Measure wall time, RSS delta and process peak RSS around a block."""
    m = Measurement(label=label)
    r0 = _rss_mb()
    t0 = time.perf_counter()
    try:
        yield m
    finally:
        m.seconds = time.perf_counter() - t0
        m.delta_rss_mb = _rss_mb() - r0
        m.peak_rss_mb = _peak_rss_mb()
        if record_env:
            m.environment = environment_report()
        LOG.debug("%s: %.3fs, peak RSS %.0f MB", label, m.seconds, m.peak_rss_mb)


def timed_call(label: str, fn: Callable[..., Any], *args, **kwargs) -> tuple[Any, Measurement]:
    """Call ``fn`` and return ``(result, measurement)``."""
    with profile(label) as m:
        out = fn(*args, **kwargs)
    return out, m


def scaling_exponent(sizes, seconds) -> float:
    """Least-squares slope of ``log(seconds)`` against ``log(size)``.

    Reported alongside the theoretical exponent so that a claimed complexity can
    be checked against measurement rather than asserted.
    """
    import numpy as np

    s = np.asarray(sizes, dtype=float)
    t = np.asarray(seconds, dtype=float)
    ok = (s > 0) & (t > 0)
    if ok.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.log(s[ok]), np.log(t[ok]), 1)[0])
