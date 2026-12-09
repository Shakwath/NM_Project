"""Smoothness / oscillation diagnostics and noise-sensitivity experiments."""
from __future__ import annotations

import numpy as np

from ..algorithms import build


def _turning_points(v, tol):
    d = np.diff(v)
    d = d[np.abs(d) > tol]
    return int(np.sum(np.sign(d[1:]) != np.sign(d[:-1]))) if d.size > 1 else 0


def shape_metrics(t, p, y_nodes):
    """Oscillation measures of the curve p(t) relative to the data it interpolates:
    turning points, total-variation ratio TV(P)/TV(data) (1 = no extra wiggles) and overshoot."""
    t, p, y = np.asarray(t), np.asarray(p, dtype=np.float64), np.asarray(y_nodes, dtype=np.float64)
    ok = np.isfinite(p)
    p = p[ok]
    scale = max(float(np.max(np.abs(y))), 1e-300)
    tv_p, tv_d = float(np.sum(np.abs(np.diff(p)))), float(np.sum(np.abs(np.diff(y))))
    return {"turning points (curve)": _turning_points(p, 1e-9 * scale),
            "turning points (data)": _turning_points(y, 1e-12 * scale),
            "variation ratio TV(P)/TV(data)": tv_p / tv_d if tv_d > 0 else float("nan"),
            "overshoot above data max": max(0.0, float(p.max() - y.max())),
            "overshoot below data min": max(0.0, float(y.min() - p.min()))}


def noise_sensitivity(method, x, y, grid, sigma, trials=20, seed=0, degree=None, truth=None):
    """Perturb y by N(0, sigma^2) and measure how much the interpolant moves.

    amplification = max_t |P_noisy - P_clean| / sigma (averaged over trials). Interpolation
    reproduces the noisy data exactly, so noise is never removed (it can be amplified)."""
    rng = np.random.default_rng(seed)
    base = np.asarray(build(method, x, y, degree=degree)(grid), dtype=np.float64)
    amp, rm = [], []
    for _ in range(trials):
        yn = y + rng.normal(0.0, sigma, len(y))
        pn = np.asarray(build(method, x, yn, degree=degree)(grid), dtype=np.float64)
        amp.append(np.nanmax(np.abs(pn - base)) / sigma)
        if truth is not None:
            rm.append(float(np.sqrt(np.nanmean((pn - truth) ** 2))))
    out = {"method": method, "sigma": sigma, "trials": trials,
           "mean amplification": float(np.mean(amp)), "max amplification": float(np.max(amp))}
    if truth is not None:
        out["mean RMSE vs truth"] = float(np.mean(rm))
    return out


def polynomial_regression(x, y, degree):
    """Least-squares polynomial (approximation, NOT interpolation): it does not pass through the data."""
    return np.polynomial.Polynomial.fit(np.asarray(x, float), np.asarray(y, float), degree)
