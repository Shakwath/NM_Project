"""Inverse interpolation: solve P(x) = y* by successive approximation x_{k+1} = g(x_k)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class InverseResult:
    converged: bool
    x: float
    residual: float
    iterations: int
    message: str
    history: list = field(default_factory=list)
    other_branches: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    g_description: str = ""


def successive_approximation(P, y_target, branch, x0=None, tol=1e-10, max_iter=100,
                             domain=None, grid=2001, scheme="chord"):
    """Fixed-point iteration x_{k+1} = g(x_k) on the chosen branch [a, b].

    scheme="chord":  g(x) = x - (P(x) - y*) / m, m = chord slope (P(b)-P(a))/(b-a) (converges where |1 - P'/m| < 1).
    scheme="newton": g(x) = x - (P(x) - y*) / P'(x), P' by central difference; if a step leaves the maintained
                     sign-change bracket (or P' = 0) the bracket midpoint is used instead (safeguard).
    Stops when |P(x_k) - y*| <= tol and |x_{k+1} - x_k| <= tol.

    Only the selected branch is solved: uniqueness is NOT claimed outside it; other sign changes
    of P - y* on `domain` are reported as other_branches."""
    a, b = float(branch[0]), float(branch[1])
    res = InverseResult(False, float("nan"), float("nan"), 0, "", g_description="")
    if not (np.isfinite(a) and np.isfinite(b) and a < b):
        res.message = "invalid branch: need finite a < b"
        return res
    if not (tol > 0 and max_iter >= 1):
        res.message = "tolerance must be positive and max_iter >= 1"
        return res
    fa, fb = float(P(a)) - y_target, float(P(b)) - y_target
    if not (np.isfinite(fa) and np.isfinite(fb)):
        res.message = "P is not finite at the branch ends (outside the interpolation range?)"
        return res
    # other crossings over the whole domain (informational)
    if domain is not None:
        g = np.linspace(domain[0], domain[1], grid)
        v = np.asarray(P(g)) - y_target
        sc = np.where(np.sign(v[:-1]) * np.sign(v[1:]) < 0)[0]
        for i in sc:
            lo, hi = g[i], g[i + 1]
            if not (lo >= a and hi <= b):
                res.other_branches.append((float(lo), float(hi)))
    # branch checks
    gb = np.linspace(a, b, 401)
    vb = np.asarray(P(gb))
    dv = np.diff(vb)
    if not (np.all(dv >= 0) or np.all(dv <= 0)):
        res.warnings.append("P is not monotone on the chosen branch: the root there may be non-unique "
                            "and the iteration may converge to any of them.")
    if fa * fb > 0:
        res.message = ("target y* is not bracketed on the selected branch (P(a) - y* and P(b) - y* "
                       "have the same sign): no solution is guaranteed there")
        return res
    m = (fb - fa) / (b - a)
    if m == 0:
        res.message = "chord slope is zero on the branch; g is undefined"
        return res
    if scheme == "newton":
        res.g_description = ("g(x) = x - (P(x) - y*)/P'(x), P' by central difference; steps leaving the current "
                             "sign-change bracket use its midpoint (safeguard)")
    else:
        res.g_description = (f"g(x) = x - (P(x) - y*)/m with m = (P(b)-P(a))/(b-a) = {m:.6g}; "
                             f"converges where |1 - P'(x)/m| < 1")
    lo_b, hi_b = a, b
    hstep = 1e-6 * (b - a)
    x = a - fa * (b - a) / (fb - fa) if x0 is None else float(x0)
    if not (a <= x <= b):
        res.warnings.append("initial guess outside the branch; moved to the branch midpoint")
        x = 0.5 * (a + b)
    prev_res, worse = abs(float(P(x)) - y_target), 0
    res.history.append({"k": 0, "x_k": x, "P(x_k)": float(P(x)), "residual": prev_res, "step": float("nan")})
    for k in range(1, max_iter + 1):
        px = float(P(x))
        if scheme == "newton":
            if (px - y_target) * fa >= 0:
                lo_b = x
            else:
                hi_b = x
            xl, xr = max(a, x - hstep), min(b, x + hstep)
            dP = (float(P(xr)) - float(P(xl))) / (xr - xl) if xr > xl else 0.0
            x_new = x - (px - y_target) / dP if dP != 0 else 0.5 * (lo_b + hi_b)
            if not (lo_b <= x_new <= hi_b):
                x_new = 0.5 * (lo_b + hi_b)
        else:
            x_new = x - (px - y_target) / m
        if not np.isfinite(x_new):
            res.message = "iteration produced a non-finite value (diverged)"
            res.iterations = k
            return res
        if x_new < a or x_new > b:
            res.history.append({"k": k, "x_k": x_new, "P(x_k)": float("nan"), "residual": float("nan"),
                                "step": x_new - x})
            res.message = f"iterate left the selected branch [{a:.6g}, {b:.6g}] (g is not a contraction there)"
            res.iterations, res.x = k, float(x_new)
            return res
        pn = float(P(x_new))
        r = abs(pn - y_target)
        res.history.append({"k": k, "x_k": float(x_new), "P(x_k)": pn, "residual": r, "step": float(x_new - x)})
        worse = worse + 1 if r > prev_res else 0
        if r <= tol and abs(x_new - x) <= tol:
            res.converged, res.x, res.residual, res.iterations = True, float(x_new), r, k
            res.message = f"converged in {k} iterations: residual {r:.3e} <= tol {tol:g}"
            return res
        if worse >= 5:
            res.x, res.residual, res.iterations = float(x_new), r, k
            res.message = "residual increased for 5 consecutive iterations: diverging, choose a narrower branch"
            return res
        prev_res, x = r, float(x_new)
    res.x, res.residual, res.iterations = float(x), prev_res, max_iter
    res.message = f"not converged after {max_iter} iterations (residual {prev_res:.3e} > tol {tol:g})"
    return res
