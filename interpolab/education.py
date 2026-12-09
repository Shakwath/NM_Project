"""Teaching material shown in the 'Learn' tab (formulas, applicability, Runge, noise, application)."""
from __future__ import annotations

import numpy as np

from .algorithms import LagrangeInterpolant, NaturalCubicSpline, NewtonInterpolant, PiecewiseLinearInterpolant

FORMULAS = [
    ("Lagrange", r"P(x)=\sum_{i=0}^{n} y_i L_i(x),\qquad L_i(x)=\prod_{j\neq i}\frac{x-x_j}{x_i-x_j}"),
    ("Barycentric form (used for evaluation)",
     r"P(x)=\frac{\sum_i \frac{w_i}{x-x_i}y_i}{\sum_i \frac{w_i}{x-x_i}},\qquad w_i=\frac{1}{\prod_{j\neq i}(x_i-x_j)}"),
    ("Newton divided differences",
     r"f[x_i,\dots,x_{i+k}]=\frac{f[x_{i+1},\dots,x_{i+k}]-f[x_i,\dots,x_{i+k-1}]}{x_{i+k}-x_i},\quad "
     r"P(x)=\sum_{k=0}^{n} f[x_0,\dots,x_k]\prod_{j<k}(x-x_j)"),
    ("Polynomial error",
     r"f(x)-P(x)=\frac{f^{(n+1)}(\xi)}{(n+1)!}\prod_{i=0}^{n}(x-x_i)"),
    ("Piecewise linear",
     r"P(x)=y_i+(y_{i+1}-y_i)\frac{x-x_i}{x_{i+1}-x_i},\quad x\in[x_i,x_{i+1}]"),
    ("Natural cubic spline",
     r"S_i(x)=a_i+b_i(x-x_i)+c_i(x-x_i)^2+d_i(x-x_i)^3,\quad "
     r"h_{i-1}M_{i-1}+2(h_{i-1}+h_i)M_i+h_iM_{i+1}=6\Big(\tfrac{y_{i+1}-y_i}{h_i}-\tfrac{y_i-y_{i-1}}{h_{i-1}}\Big),\ M_0=M_n=0"),
    ("Errors",
     r"r_i=y_i-P(x_i),\quad e_j=f(t_j)-P(t_j),\quad \mathrm{MAE}=\tfrac1m\sum|e_j|,\quad \mathrm{RMSE}=\sqrt{\tfrac1m\sum e_j^2}"),
    ("Successive approximation (inverse interpolation)",
     r"x_{k+1}=g(x_k)=x_k-\frac{P(x_k)-y^*}{m},\quad m=\frac{P(b)-P(a)}{b-a},\quad |P(x_k)-y^*|\le \mathrm{tol}"),
]

APPLICABILITY = [
    {"method": "Lagrange", "continuity": "C-infinity", "cost": "O(n^2) weights, O(n) per query",
     "good for": "few nodes, smooth data, theory", "limitations": "Runge oscillation for many/uniform nodes; unstable at high degree; extrapolation explodes"},
    {"method": "Newton divided difference", "continuity": "C-infinity", "cost": "O(n^2) table, O(n) per query",
     "good for": "same polynomial as Lagrange; cheap to add nodes; shows the differences", "limitations": "same polynomial as Lagrange, so same Runge problem; node order affects rounding"},
    {"method": "Piecewise linear", "continuity": "C0", "cost": "O(n) build, O(log n) per query",
     "good for": "robust, never overshoots, noisy or sparse data", "limitations": "only O(h^2) accurate; slope jumps at nodes"},
    {"method": "Natural cubic spline", "continuity": "C2", "cost": "O(n) tridiagonal solve",
     "good for": "smooth curves through irregular nodes", "limitations": "forced S''=0 at ends costs accuracy near ends; can overshoot monotone data"},
    {"method": "PCHIP (optional)", "continuity": "C1", "cost": "O(n)", "good for": "monotone data / no overshoot",
     "limitations": "lower smoothness than the spline"},
]

RUNGE_TEXT = (
    "**Runge phenomenon.** A single polynomial of degree n through many *equally spaced* (or irregular but "
    "evenly spread) nodes can oscillate violently near the interval ends, and the error can *grow* as n "
    "increases, even for a smooth function such as 1/(1+25x^2). The error formula contains the node polynomial "
    "prod(x - x_i), which is largest near the ends for uniform nodes, and high derivatives of f grow quickly. "
    "Chebyshev-like nodes (denser near the ends) minimise max|prod(x - x_i)| and avoid the problem; "
    "piecewise methods avoid it by never using a high degree.")

NOISE_TEXT = (
    "**Interpolation does not remove noise.** Interpolation forces the curve through every measured value, so "
    "measurement noise is reproduced exactly at the nodes and then propagated between them. High-degree "
    "global polynomials can even *amplify* the noise (the Lebesgue constant of the node set measures the worst-case "
    "amplification). If the data are noisy, use smoothing or regression (a least-squares fit does not pass through "
    "the points) and treat interpolation as exact only when the data are trustworthy.")

APPLICATION_TEXT = {
    "Scenario": "A temperature logger records irregularly (battery saving, dropouts), leaving gaps of up to 2.5 hours in a 24 h day. "
                "We want temperature at times without a reading.",
    "Units": "x = hour of day (h, 0-24); y = air temperature (deg C).",
    "Data": "sample_data/sensor_temperature_sample.csv is SYNTHETIC illustrative data (a diurnal sine curve plus small noise), "
            "not a real measurement. Replace it with your own logger file (two columns: hour, temperature).",
    "Assumptions": "Temperature varies smoothly between readings; readings are accurate to roughly +/-0.3 deg C; no sudden events "
                   "(rain, door opened) between readings; times are exact.",
    "Limitations": "Interpolation cannot know about events inside a gap; estimates in long gaps are less reliable; "
                   "noisy readings are reproduced, not smoothed; extrapolation beyond the first/last reading is not supported "
                   "unless explicitly enabled; accuracy is judged on held-out readings only.",
}


def worked_example(q=2.0):
    """Hand-checkable example (nodes 0, 1, 3; values 1, 3, 2) computed with the library itself."""
    x, y = np.array([0.0, 1.0, 3.0]), np.array([1.0, 3.0, 2.0])
    L, N = LagrangeInterpolant(x, y), NewtonInterpolant(x, y)
    c = L.contributions(q)
    st = N.steps(q)
    lin, sp = PiecewiseLinearInterpolant(x, y), NaturalCubicSpline(x, y)
    lines = [f"Data: (0, 1), (1, 3), (3, 2); query x = {q:g}.", "",
             "**Lagrange.** " + " + ".join(f"{y[i]:g}*L{i}({q:g})" for i in range(3)) +
             " with L = [" + ", ".join(f"{v:.4f}" for v in c["L"]) + "], contributions [" +
             ", ".join(f"{v:.4f}" for v in c["term"]) + f"], so P({q:g}) = {c['value']:.6f}.", "",
             "**Newton.** f[x0] = 1, f[x0,x1] = (3-1)/(1-0) = 2, f[x1,x2] = (2-3)/(3-1) = -0.5, "
             "f[x0,x1,x2] = (-0.5-2)/(3-0) = -0.833333. "
             f"P({q:g}) = 1 + 2({q:g}-0) - 0.833333({q:g}-0)({q:g}-1) = {st['value']:.6f} "
             "(same polynomial as Lagrange).", "",
             f"**Piecewise linear.** {q:g} lies in [1, 3]: P = 3 + (2-3)({q:g}-1)/(3-1) = {lin(q):.6f}.", "",
             f"**Natural cubic spline.** one interior unknown M1: 2(1+2)M1 = 6((2-3)/2 - (3-1)/1) = -15 so M1 = -2.5; "
             f"S({q:g}) = {sp(q):.6f}."]
    return "\n".join(lines)
