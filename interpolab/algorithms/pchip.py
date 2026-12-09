"""Optional: monotone piecewise cubic Hermite interpolation (Fritsch-Carlson / PCHIP)."""
from __future__ import annotations

import numpy as np

from .base import Interpolant, find_interval


def _end_slope(h0, h1, d0, d1):
    s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if np.sign(s) != np.sign(d0):
        return 0.0
    if np.sign(d0) != np.sign(d1) and abs(s) > 3 * abs(d0):
        return 3 * d0
    return s


class PchipInterpolant(Interpolant):
    name = "PCHIP (monotone cubic)"
    continuity = "C1 (shape preserving, no overshoot)"

    def _build(self):
        x, y, n = self.x, self.y, self.n
        h = np.diff(x)
        delta = np.diff(y) / h
        d = np.zeros(n, dtype=self.dtype)
        if n == 2:
            d[:] = delta[0]
        else:
            for k in range(1, n - 1):
                if delta[k - 1] * delta[k] > 0:
                    w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
                    d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
            d[0] = _end_slope(h[0], h[1], delta[0], delta[1])
            d[-1] = _end_slope(h[-1], h[-2], delta[-1], delta[-2])
        self.h, self.delta, self.d = h, delta, d

    @property
    def degree_used(self):
        return 3

    def _evaluate(self, t):
        i = find_interval(self.x, t)
        h = self.h[i]
        s = (t - self.x[i]) / h
        h00 = (1 + 2 * s) * (1 - s) ** 2
        h10 = s * (1 - s) ** 2
        h01 = s * s * (3 - 2 * s)
        h11 = s * s * (s - 1)
        return h00 * self.y[i] + h10 * h * self.d[i] + h01 * self.y[i + 1] + h11 * h * self.d[i + 1]

    def equation_text(self):
        return ("PCHIP: cubic Hermite on each interval with Fritsch-Carlson slopes\n"
                "slopes d_i = " + ", ".join(f"{float(v):.6g}" for v in self.d[:10])
                + (" ..." if self.n > 10 else ""))
