"""Construction and evaluation timing (plotting and file I/O are never included)."""
from __future__ import annotations

import time

import numpy as np

from ..algorithms import build


def _median_time(fn, repeats):
    fn()                                   # warm-up (imports, caches)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def time_method(method, x, y, t, degree=None, dtype=np.float64, repeats=5):
    """Median construction time and median evaluation time (for all queries t), recorded
    together with node count, degree, precision and query count."""
    interp = build(method, x, y, degree=degree, dtype=dtype)
    c = _median_time(lambda: build(method, x, y, degree=degree, dtype=dtype), repeats)
    e = _median_time(lambda: interp(t, extrapolate=True), repeats)
    return {"method": method, "n_nodes": int(len(x)), "degree": interp.degree_used,
            "precision": np.dtype(dtype).name, "n_queries": int(np.size(t)),
            "construct_ms": c * 1e3, "evaluate_ms": e * 1e3, "repeats": repeats}
