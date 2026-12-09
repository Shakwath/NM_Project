"""Lagrange interpolation: P(x) = sum_i y_i L_i(x), L_i(x) = prod_{j!=i} (x-x_j)/(x_i-x_j)."""
from __future__ import annotations

import numpy as np

from .base import WindowedPolynomial, fmt_shift


def barycentric_weights(x, scale=True):
    """w_j = 1 / prod_{k!=j}(x_j - x_k). Differences are divided by the interval
    capacity (b-a)/4 so that products neither overflow nor underflow; the common
    scale factor cancels in the barycentric formula."""
    x = np.asarray(x)
    n = x.size
    cap = (x[-1] - x[0]) / 4 if (scale and n > 1) else 1.0
    w = np.empty_like(x)
    for j in range(n):
        d = (x[j] - np.delete(x, j)) / cap
        w[j] = 1.0 / np.prod(d)
    return w


def lagrange_basis(xs, i, t):
    """Textbook basis polynomial L_i(t) on nodes xs."""
    t = np.asarray(t)
    L = np.ones_like(t)
    for j in range(len(xs)):
        if j != i:
            L = L * (t - xs[j]) / (xs[i] - xs[j])
    return L


class LagrangeInterpolant(WindowedPolynomial):
    name = "Lagrange"
    continuity = "C-infinity (global polynomial)"

    def _build_poly(self):
        self._w = {}

    def weights(self, s=0):
        if (s, self.m) not in self._w:
            self._w[(s, self.m)] = barycentric_weights(self.x[s:s + self.m])
        return self._w[(s, self.m)]

    def _eval_window(self, t, s):
        """Second (true) barycentric form; exact node hits return y_i."""
        xs, ys, ws = self.x[s:s + self.m], self.y[s:s + self.m], self.weights(s)
        diff = t[:, None] - xs[None, :]
        with np.errstate(all="ignore"):
            tmp = ws[None, :] / diff
            res = (tmp @ ys) / tmp.sum(axis=1)
        hit = diff == 0
        rows = hit.any(axis=1)
        if rows.any():
            res[rows] = ys[hit[rows].argmax(axis=1)]
        return res

    def evaluate_direct(self, t):
        """Textbook form sum y_i L_i(t) (used to cross-check the barycentric form)."""
        t = np.atleast_1d(np.asarray(t, dtype=self.dtype))
        out = np.empty_like(t)
        for k, tk in enumerate(t):
            out[k] = self.contributions(tk)["value"]
        return out

    def contributions(self, q):
        """Per-node basis values and contributions y_i * L_i(q) for the active stencil."""
        s, idx = self.stencil(q)
        xs, ys = self.x[idx], self.y[idx]
        qq = np.asarray([q], dtype=self.dtype)
        L = np.array([lagrange_basis(xs, i, qq)[0] for i in range(self.m)], dtype=self.dtype)
        terms = ys * L
        return {"index": idx, "x": xs, "y": ys, "L": L, "term": terms,
                "cumulative": np.cumsum(terms), "value": float(terms.sum())}

    def basis_curve(self, i_local, t, s=0):
        """L_i(t) for plotting a single basis polynomial of a stencil."""
        return lagrange_basis(self.x[s:s + self.m], i_local, np.asarray(t, dtype=self.dtype))

    def equation_text(self, max_nodes=8):
        kind = (f"degree {self.m - 1} on all {self.n} nodes" if not self.local
                else f"local degree {self.m - 1} ({self.m}-node stencil per query)")
        lines = [f"Lagrange interpolation, {kind}",
                 "P(x) = sum_i y_i L_i(x),   L_i(x) = prod_{j != i} (x - x_j) / (x_i - x_j)"]
        if not self.local and self.n <= max_nodes:
            for i in range(self.n):
                num = "".join(fmt_shift(self.x[j]) for j in range(self.n) if j != i)
                den = np.prod([self.x[i] - self.x[j] for j in range(self.n) if j != i])
                lines.append(f"  i={i}: {float(self.y[i]):.6g} * {num} / {float(den):.6g}")
        return "\n".join(lines)
