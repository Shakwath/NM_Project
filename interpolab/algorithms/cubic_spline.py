"""Natural cubic spline: tridiagonal (Thomas) solve for the second derivatives."""
from __future__ import annotations

import numpy as np

from .base import Interpolant, InterpolationError, find_interval


def solve_tridiagonal(lower, diag, upper, rhs):
    """Thomas algorithm. lower/upper have length n-1, diag/rhs length n."""
    n = len(diag)
    cp = np.empty(max(n - 1, 0), dtype=diag.dtype)
    dp = np.empty(n, dtype=diag.dtype)
    if diag[0] == 0:
        raise InterpolationError("zero pivot in tridiagonal solve")
    if n > 1:
        cp[0] = upper[0] / diag[0]
    dp[0] = rhs[0] / diag[0]
    for i in range(1, n):
        denom = diag[i] - lower[i - 1] * cp[i - 1]
        if denom == 0:
            raise InterpolationError("zero pivot in tridiagonal solve")
        if i < n - 1:
            cp[i] = upper[i] / denom
        dp[i] = (rhs[i] - lower[i - 1] * dp[i - 1]) / denom
    sol = np.empty(n, dtype=diag.dtype)
    sol[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        sol[i] = dp[i] - cp[i] * sol[i + 1]
    return sol


class NaturalCubicSpline(Interpolant):
    name = "Natural cubic spline"
    continuity = "C2 (value, slope and curvature continuous)"

    def _build(self):
        x, y, n = self.x, self.y, self.n
        h = np.diff(x)
        delta = np.diff(y) / h
        M = np.zeros(n, dtype=self.dtype)                     # second derivatives, M_0 = M_{n-1} = 0
        if n > 2:
            off = h[1:-1]
            diag = 2 * (h[:-1] + h[1:])
            rhs = 6 * (delta[1:] - delta[:-1])
            M[1:-1] = solve_tridiagonal(off, diag, off, rhs)
        self.h, self.delta, self.M = h, delta, M
        self.a = y[:-1].copy()
        self.b = delta - h * (2 * M[:-1] + M[1:]) / 6
        self.c = M[:-1] / 2
        self.d = (M[1:] - M[:-1]) / (6 * h)

    @property
    def degree_used(self):
        return 3

    def _end_slopes(self):
        h = self.h[-1]
        s_end = self.b[-1] + 2 * self.c[-1] * h + 3 * self.d[-1] * h * h
        return self.b[0], s_end

    def _segment_eval(self, t, order=0):
        i = find_interval(self.x, t)
        dt = t - self.x[i]
        a, b, c, d = self.a[i], self.b[i], self.c[i], self.d[i]
        if order == 0:
            out = a + dt * (b + dt * (c + dt * d))
        elif order == 1:
            out = b + dt * (2 * c + 3 * d * dt)
        else:
            out = 2 * c + 6 * d * dt
        # natural spline continues linearly beyond the end knots (S'' = 0 there)
        s0, s1 = self._end_slopes()
        left, right = t < self.x[0], t > self.x[-1]
        for mask, xe, ye, se in ((left, self.x[0], self.y[0], s0), (right, self.x[-1], self.y[-1], s1)):
            if mask.any():
                out[mask] = ye + se * (t[mask] - xe) if order == 0 else (se if order == 1 else 0)
        return out

    def _evaluate(self, t):
        return self._segment_eval(t, 0)

    def derivative(self, t, order=1, extrapolate=False):
        ta = np.atleast_1d(np.asarray(t, dtype=self.dtype))
        out = self._segment_eval(ta, order)
        if not extrapolate:
            out = np.where((ta >= self.x[0]) & (ta <= self.x[-1]), out, np.nan)
        return out

    def knots_table(self):
        return [{"segment": i, "x_i": float(self.x[i]), "x_i+1": float(self.x[i + 1]),
                 "a (=y_i)": float(self.a[i]), "b": float(self.b[i]),
                 "c (=M_i/2)": float(self.c[i]), "d": float(self.d[i]), "M_i": float(self.M[i])}
                for i in range(self.n - 1)]

    def verify(self, tol=1e-9):
        """Check value, slope and curvature continuity at interior knots, the natural end
        conditions and the interpolation conditions."""
        h, a, b, c, d = self.h, self.a, self.b, self.c, self.d
        jv = js = jc = 0.0
        for i in range(self.n - 2):
            jv = max(jv, abs(a[i] + b[i] * h[i] + c[i] * h[i] ** 2 + d[i] * h[i] ** 3 - a[i + 1]))
            js = max(js, abs(b[i] + 2 * c[i] * h[i] + 3 * d[i] * h[i] ** 2 - b[i + 1]))
            jc = max(jc, abs(2 * c[i] + 6 * d[i] * h[i] - 2 * c[i + 1]))
        end0 = abs(2 * c[0])
        endn = abs(2 * c[-1] + 6 * d[-1] * h[-1])
        resid = float(np.max(np.abs(self(self.x) - self.y)))
        sv, ss, sc = (1 + np.abs(self.y).max(), 1 + np.abs(b).max(), 1 + np.abs(self.M).max())
        res = {"value_jump": float(jv), "slope_jump": float(js), "curvature_jump": float(jc),
               "S''(x_0)": float(end0), "S''(x_n)": float(endn), "node_residual": resid}
        res["ok"] = bool(jv <= tol * sv and js <= tol * ss and jc <= tol * sc
                         and end0 <= tol * sc and endn <= tol * sc and resid <= tol * sv)
        return res

    def equation_text(self):
        lines = ["Natural cubic spline (S'' = 0 at both ends; C2 at interior knots)",
                 "S_i(x) = a_i + b_i (x-x_i) + c_i (x-x_i)^2 + d_i (x-x_i)^3  on [x_i, x_{i+1}]"]
        for r in self.knots_table():
            lines.append(f"  [{r['x_i']:.6g}, {r['x_i+1']:.6g}]: a={r['a (=y_i)']:.6g} b={r['b']:.6g} "
                         f"c={r['c (=M_i/2)']:.6g} d={r['d']:.6g}")
        return "\n".join(lines)
