"""Shared infrastructure for every interpolant (validation, interval search, windows)."""
from __future__ import annotations

import numpy as np


class InterpolationError(ValueError):
    """Raised when an interpolant cannot be constructed or evaluated."""


def check_nodes(x, y, dtype=np.float64, min_points=2):
    """Validate and convert nodes. Nodes must be finite, distinct and increasing."""
    xa = np.asarray(x, dtype=np.float64).ravel().astype(dtype)
    ya = np.asarray(y, dtype=np.float64).ravel().astype(dtype)
    if xa.shape != ya.shape:
        raise InterpolationError("x and y must have the same length")
    if xa.size < min_points:
        raise InterpolationError(f"at least {min_points} nodes are required (got {xa.size})")
    if not (np.isfinite(xa).all() and np.isfinite(ya).all()):
        raise InterpolationError("nodes contain non-finite values")
    if np.any(np.diff(xa) <= 0):
        raise InterpolationError(
            "nodes must be distinct and strictly increasing "
            f"(in {np.dtype(dtype).name} precision some nodes coincide or are unsorted)")
    return xa, ya


def find_interval(x, t):
    """Index i of the interval [x_i, x_{i+1}] that serves t (clipped to 0..n-2)."""
    i = np.searchsorted(x, t, side="right") - 1
    return np.clip(i, 0, len(x) - 2)


def stencil_start(x, t, m):
    """First node index of the m-node contiguous stencil centred on t's interval."""
    n = len(x)
    if m >= n:
        return np.zeros(np.shape(t), dtype=int)
    i = find_interval(x, t)
    return np.clip(i - (m - 1) // 2, 0, n - m)


def fmt_shift(xj):
    """'(x - 0.3)' / '(x + 0.3)' text for readable equations."""
    return f"(x - {xj:.6g})" if xj >= 0 else f"(x + {-xj:.6g})"


class Interpolant:
    """Base class. Subclasses implement _build() and _evaluate(t)."""

    name = "Interpolant"
    min_points = 2
    continuity = "C0"

    def __init__(self, x, y, dtype=np.float64):
        self.dtype = np.dtype(dtype)
        self.x, self.y = check_nodes(x, y, self.dtype, self.min_points)
        self.n = int(self.x.size)
        self._build()

    # -- to be provided by subclasses ------------------------------------
    def _build(self):
        pass

    def _evaluate(self, t):
        raise NotImplementedError

    def equation_text(self) -> str:
        return self.name

    # -- common API ------------------------------------------------------
    @property
    def domain(self):
        return float(self.x[0]), float(self.x[-1])

    @property
    def degree_used(self):
        return None

    def is_extrapolation(self, t):
        t = np.asarray(t, dtype=np.float64)
        return (t < self.x[0]) | (t > self.x[-1])

    def __call__(self, t, extrapolate=False):
        """Evaluate at t. Outside the node range the result is NaN unless extrapolate=True."""
        scalar = np.ndim(t) == 0
        ta = np.atleast_1d(np.asarray(t, dtype=np.float64))
        flat = ta.ravel()
        inside = (flat >= self.x[0]) & (flat <= self.x[-1])
        with np.errstate(all="ignore"):
            out = self._evaluate(flat.astype(self.dtype))
        if not extrapolate:
            out = np.where(inside, out, np.nan)
        out = out.reshape(ta.shape)
        return float(out[0]) if scalar else out


class WindowedPolynomial(Interpolant):
    """Polynomial interpolant on all nodes (global) or on a local stencil of degree+1 nodes."""

    def __init__(self, x, y, degree=None, dtype=np.float64):
        self.degree = degree
        super().__init__(x, y, dtype)

    def _build(self):
        if self.degree is None or self.degree >= self.n - 1:
            self.m, self.local = self.n, False
        else:
            if self.degree < 1:
                raise InterpolationError("degree must be at least 1")
            self.m, self.local = int(self.degree) + 1, True
        self._build_poly()

    def _build_poly(self):
        pass

    def _eval_window(self, t, s):
        raise NotImplementedError

    @property
    def degree_used(self):
        return self.m - 1

    def stencil(self, q):
        """(start index, node indices) of the stencil that serves query q."""
        s = int(stencil_start(self.x, np.atleast_1d(np.asarray(q, dtype=np.float64)), self.m)[0])
        return s, np.arange(s, s + self.m)

    def _evaluate(self, t):
        if not self.local:
            return self._eval_window(t, 0)
        starts = stencil_start(self.x, t, self.m)
        out = np.empty_like(t)
        for s in np.unique(starts):
            mask = starts == s
            out[mask] = self._eval_window(t[mask], int(s))
        return out
