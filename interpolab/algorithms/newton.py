"""Newton divided-difference interpolation with nested (Horner-like) evaluation."""
from __future__ import annotations

import numpy as np

from .base import WindowedPolynomial, fmt_shift


def divided_difference_table(x, y):
    """T[i, k] = f[x_i, ..., x_{i+k}], built with the recurrence
    f[x_i..x_{i+k}] = (f[x_{i+1}..x_{i+k}] - f[x_i..x_{i+k-1}]) / (x_{i+k} - x_i)."""
    n = len(x)
    T = np.full((n, n), np.nan, dtype=np.asarray(y).dtype)
    T[:, 0] = y
    for k in range(1, n):
        T[: n - k, k] = (T[1: n - k + 1, k - 1] - T[: n - k, k - 1]) / (x[k:] - x[: n - k])
    return T


def newton_eval(coef, nodes, t):
    """Nested form c0 + (t-x0)(c1 + (t-x1)(c2 + ...))."""
    res = np.full_like(t, coef[-1])
    for k in range(len(coef) - 2, -1, -1):
        res = coef[k] + (t - nodes[k]) * res
    return res


class NewtonInterpolant(WindowedPolynomial):
    name = "Newton divided difference"
    continuity = "C-infinity (global polynomial)"

    def _build_poly(self):
        self.table = divided_difference_table(self.x, self.y)

    def coefficients(self, s=0):
        return self.table[s, : self.m]

    def _eval_window(self, t, s):
        return newton_eval(self.coefficients(s), self.x[s: s + self.m - 1], t)

    def partial_evaluate(self, t, k, s=0):
        """Value of the Newton series truncated after term k (for step-by-step views)."""
        t = np.asarray(t, dtype=self.dtype)
        c = self.coefficients(s)[: k + 1]
        return newton_eval(c, self.x[s: s + max(k, 1)], t) if k > 0 else np.full_like(t, c[0])

    def steps(self, q):
        """Term-by-term evaluation at q: c_k, prod_{j<k}(q - x_j), term and running sum."""
        s, idx = self.stencil(q)
        c = self.coefficients(s)
        nodes = self.x[s: s + self.m - 1]
        prods = np.ones(self.m, dtype=self.dtype)
        for k in range(1, self.m):
            prods[k] = prods[k - 1] * (self.dtype.type(q) - nodes[k - 1])
        terms = c * prods
        return {"k": np.arange(self.m), "index": idx, "coef": c, "product": prods,
                "term": terms, "cumulative": np.cumsum(terms), "value": float(terms.sum())}

    def monomial_coefficients(self):
        """Power-basis coefficients (ascending) of the global polynomial. Ill-conditioned for large n."""
        c, nodes = self.coefficients(0).astype(np.float64), self.x.astype(np.float64)
        poly = np.array([c[-1]])
        for k in range(len(c) - 2, -1, -1):
            poly = np.convolve(poly, [1.0, -nodes[k]])
            poly[-1] += c[k]
        return poly[::-1]

    def equation_text(self, max_terms=8):
        kind = (f"degree {self.m - 1} on all {self.n} nodes" if not self.local
                else f"local degree {self.m - 1} ({self.m}-node stencil per query)")
        lines = [f"Newton divided-difference interpolation, {kind}",
                 "P(x) = f[x0] + f[x0,x1](x-x0) + f[x0,x1,x2](x-x0)(x-x1) + ..."]
        if not self.local:
            c = self.coefficients(0)
            parts = []
            for k in range(min(self.m, max_terms)):
                basis = "".join(fmt_shift(self.x[j]) for j in range(k))
                parts.append(f"{float(c[k]):+.6g}{('*' + basis) if basis else ''}")
            lines.append("P(x) = " + " ".join(parts) + (" + ..." if self.m > max_terms else ""))
            if self.m <= 10:
                mono = self.monomial_coefficients()
                lines.append("expanded: P(x) = " + " ".join(
                    f"{v:+.6g}x^{k}" if k else f"{v:+.6g}" for k, v in enumerate(mono))
                    + "   (power basis is ill-conditioned for large n)")
        return "\n".join(lines)
