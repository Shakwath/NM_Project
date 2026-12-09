"""Piecewise linear interpolation on the interval selected by binary search."""
from __future__ import annotations

import numpy as np

from .base import Interpolant, find_interval


class PiecewiseLinearInterpolant(Interpolant):
    name = "Piecewise linear"
    continuity = "C0 (slope jumps at nodes)"

    def _build(self):
        self.h = np.diff(self.x)
        self.slope = np.diff(self.y) / self.h

    @property
    def degree_used(self):
        return 1

    def segment_index(self, t):
        return find_interval(self.x, t)

    def _evaluate(self, t):
        i = self.segment_index(t)
        # P(x) = y_i + (y_{i+1} - y_i)(x - x_i)/(x_{i+1} - x_i); end segments extend linearly
        return self.y[i] + (self.y[i + 1] - self.y[i]) * (t - self.x[i]) / (self.x[i + 1] - self.x[i])

    def segments(self):
        return [{"segment": i, "x_i": float(self.x[i]), "x_i+1": float(self.x[i + 1]),
                 "slope": float(self.slope[i]), "intercept": float(self.y[i] - self.slope[i] * self.x[i])}
                for i in range(self.n - 1)]

    def equation_text(self):
        lines = ["Piecewise linear interpolation",
                 "P(x) = y_i + (y_{i+1} - y_i)(x - x_i)/(x_{i+1} - x_i)  for x in [x_i, x_{i+1}]"]
        for s in self.segments():
            lines.append(f"  [{s['x_i']:.6g}, {s['x_i+1']:.6g}]: P(x) = {s['intercept']:.6g} + {s['slope']:.6g} x")
        return "\n".join(lines)
