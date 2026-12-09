"""Systematic experiments: the 7 specification test cases and the parameter studies."""
from __future__ import annotations

import math

import numpy as np

from ..algorithms import CORE_METHODS, NaturalCubicSpline, build
from ..cases import CASES, SENSOR_CSV, case_dataset
from ..data import Dataset, compile_expression, import_csv, make_nodes, read_csv_file
from .errors import node_residuals, reference_errors
from .shape import noise_sensitivity, polynomial_regression, shape_metrics
from .timing import time_method

FUNCS = {"runge": "1/(1+25*x^2)", "sin": "sin(x)", "exp": "exp(x)"}


# ----------------------------------------------------------------------------- test cases
class _Rows:
    def __init__(self):
        self.rows = []

    def add(self, case, method, test, expected, actual, tolerance, passed, settings):
        self.rows.append({"case": case, "method": method, "test": test, "expected": expected,
                          "actual": actual, "tolerance": tolerance,
                          "result": {True: "PASS", False: "FAIL", None: "info"}[passed],
                          "settings": settings})

    def close(self, case, method, test, expected, actual, tol, settings):
        d = abs(actual - expected)
        self.add(case, method, test, f"{expected:.12g}", f"{actual:.12g} (|diff| = {d:.2e})",
                 f"{tol:.0e}", bool(d <= tol), settings)

    def leq(self, case, method, test, bound, actual, settings, what="bound"):
        self.add(case, method, test, f"<= {bound:.6e} ({what})", f"{actual:.6e}", "-", bool(actual <= bound), settings)

    def true(self, case, method, test, expected, actual, cond, settings, tol="-"):
        self.add(case, method, test, expected, actual, tol, bool(cond), settings)

    def info(self, case, method, test, actual, settings):
        self.add(case, method, test, "recorded", actual, "-", None, settings)


def _grid(a, b, m=401):
    return np.linspace(a, b, m)


def run_validation_cases():
    """Run the seven representative cases. Every row records expected value, actual value,
    tolerance and the experimental settings, as required by the specification."""
    R = _Rows()
    ev = lambda expr, t: compile_expression(expr)(t)

    # 1. linear -----------------------------------------------------------------------
    c = CASES["linear"]; x = np.array(c["nodes"], float); y = ev(c["expr"], x); t = _grid(0, 2)
    for m in CORE_METHODS:
        it = build(m, x, y)
        s = f"nodes {c['nodes']}, float64"
        R.close("1 Linear", m, "P(0.5) = 2*0.5+1", 2.0, it(0.5), 1e-12, s)
        R.leq("1 Linear", m, "max |f-P| on [0,2], 401 pts", 1e-12, reference_errors(t, ev(c["expr"], t), it(t))["max |e|"], s, "exact")

    # 2. cubic ------------------------------------------------------------------------
    c = CASES["cubic"]; x = np.array(c["nodes"], float); y = ev(c["expr"], x); t = _grid(-1, 2)
    ft = ev(c["expr"], t); s = f"nodes {c['nodes']}, 401 grid pts on [-1,2], float64"
    L, N = build("Lagrange", x, y), build("Newton divided difference", x, y)
    for m, it in (("Lagrange", L), ("Newton divided difference", N)):
        R.leq("2 Cubic", m, "max |f-P| (degree-3 polynomial is reproduced exactly)", 1e-11,
              reference_errors(t, ft, it(t))["max |e|"], s, "exact up to rounding")
    R.leq("2 Cubic", "Lagrange vs Newton", "max |P_L - P_N| (same polynomial; difference = rounding)", 1e-11,
          float(np.max(np.abs(L(t) - N(t)))), s)
    for m in ("Piecewise linear", "Natural cubic spline"):
        e = reference_errors(t, ft, build(m, x, y)(t))["max |e|"]
        R.true("2 Cubic", m, "NOT exact (linear: degree 1; natural spline: f''(x) != 0 at the ends)",
               "max error > 1e-3", f"{e:.3e}", e > 1e-3, s)

    # 3. exp --------------------------------------------------------------------------
    c = CASES["exp"]; x = np.array(c["nodes"], float); y = ev(c["expr"], x); t = _grid(0, 1.5, 601)
    ft = ev(c["expr"], t); s = f"nodes {c['nodes']}, 601 grid pts on [0,1.5], float64"
    prod = np.max(np.abs(np.prod([t - xi for xi in x], axis=0)))
    bound = math.exp(1.5) / math.factorial(4) * prod
    errs = {}
    for m in CORE_METHODS:
        errs[m] = reference_errors(t, ft, build(m, x, y)(t))["max |e|"]
    for m in ("Lagrange", "Newton divided difference"):
        R.leq("3 exp(x)", m, "max error vs polynomial error bound e^1.5/4! * max|prod(x-x_i)|", bound * (1 + 1e-9), errs[m], s, "theory")
    hmax = float(np.max(np.diff(x)))
    R.leq("3 exp(x)", "Piecewise linear", "max error vs h_max^2/8 * max f''", hmax ** 2 / 8 * math.exp(1.5) * (1 + 1e-9),
          errs["Piecewise linear"], s, "theory")
    R.info("3 exp(x)", "all", "max errors (global vs piecewise)", ", ".join(f"{k}: {v:.2e}" for k, v in errs.items()), s)

    # 4. sin clustered ----------------------------------------------------------------
    c = CASES["sin_clustered"]; x = np.array(c["nodes"], float); y = ev(c["expr"], x); t = _grid(0, math.pi, 1001)
    ft = ev(c["expr"], t); s = f"{len(x)} clustered nodes (cluster [0,0.25], gap [0.25,2.6], cluster [2.6,pi]), 1001 grid pts"
    prod = np.max(np.abs(np.prod([t - xi for xi in x], axis=0)))
    bound = prod / math.factorial(len(x))
    for m in ("Lagrange", "Newton divided difference"):
        e = reference_errors(t, ft, build(m, x, y)(t))["max |e|"]
        R.leq("4 sin clustered", m, "max error vs |f^(n)|<=1 bound prod|x-x_i|/n!", bound * (1 + 1e-9), e, s, "theory")
    el = np.abs(ft - build("Piecewise linear", x, y)(t))
    loc = float(t[el.argmax()])
    R.true("4 sin clustered", "Piecewise linear", "largest error lies inside the largest gap [0.25, 2.6]",
           "x* in [0.25, 2.6]", f"x* = {loc:.3f}, error {el.max():.3e}", 0.25 <= loc <= 2.6, s)
    es = np.abs(ft - build("Natural cubic spline", x, y)(t))
    in_gap = (t > 0.25) & (t < 2.6)
    R.true("4 sin clustered", "Natural cubic spline", "max error in gap larger than inside clusters",
           "gap error > cluster error", f"gap {es[in_gap].max():.3e}, clusters {es[~in_gap].max():.3e}",
           es[in_gap].max() > es[~in_gap].max(), s)

    # 5. Runge ------------------------------------------------------------------------
    c = CASES["runge"]; x = np.array(c["nodes"], float); y = ev(c["expr"], x); t = _grid(-1, 1, 2001)
    ft = ev(c["expr"], t); s = f"{len(x)} irregular nodes, 2001 grid pts on [-1,1], float64"
    em, sh = {}, {}
    for m in CORE_METHODS:
        p = build(m, x, y)(t)
        em[m] = reference_errors(t, ft, p)["max |e|"]
        sh[m] = shape_metrics(t, p, y)
    for m in ("Piecewise linear", "Natural cubic spline"):
        R.true("5 Runge", m, "global polynomial oscillates: max error(Lagrange) > max error(method)",
               f"{em['Lagrange']:.3e} > {em[m]:.3e}", f"Lagrange {em['Lagrange']:.3e}, {m} {em[m]:.3e}", em["Lagrange"] > em[m], s)
    R.true("5 Runge", "Lagrange", "variation ratio TV(P)/TV(data) exceeds that of piecewise linear (extra wiggles)",
           "> 1.0 (linear = 1.0)", f"{sh['Lagrange']['variation ratio TV(P)/TV(data)']:.3f}",
           sh["Lagrange"]["variation ratio TV(P)/TV(data)"] > 1.05, s)
    le = np.abs(ft - build("Lagrange", x, y)(t))
    R.true("5 Runge", "Lagrange", "largest oscillation near the interval ends (|x| > 0.8)", "|x*| > 0.8",
           f"x* = {t[le.argmax()]:.3f}", abs(t[le.argmax()]) > 0.8, s)

    # 6. natural spline structure -----------------------------------------------------
    c = CASES["spline"]; x = np.array(c["nodes"], float); y = ev(c["expr"], x); t = _grid(0, 4, 801)
    sp = NaturalCubicSpline(x, y); v = sp.verify(1e-9); s = f"{len(x)} nonuniform nodes {c['nodes']}, float64"
    for key, label in (("value_jump", "value continuity at interior knots"),
                       ("slope_jump", "slope continuity at interior knots"),
                       ("curvature_jump", "curvature continuity at interior knots"),
                       ("S''(x_0)", "S''(x_0) = 0 (natural end condition)"),
                       ("S''(x_n)", "S''(x_n) = 0 (natural end condition)"),
                       ("node_residual", "interpolation conditions S(x_i) = y_i")):
        R.leq("6 Natural spline", "Natural cubic spline", label, 1e-9, v[key], s, "tolerance")
    n = len(x); h = np.diff(x); delta = np.diff(y) / h
    A = np.zeros((n, n)); r = np.zeros(n); A[0, 0] = A[-1, -1] = 1
    for i in range(1, n - 1):
        A[i, i - 1:i + 2] = [h[i - 1], 2 * (h[i - 1] + h[i]), h[i]]
        r[i] = 6 * (delta[i] - delta[i - 1])
    M_ref = np.linalg.solve(A, r)
    R.leq("6 Natural spline", "Natural cubic spline", "second derivatives M vs independent dense solve (numpy.linalg.solve)",
          1e-10, float(np.max(np.abs(sp.M - M_ref))), s, "tolerance")
    try:
        from scipy.interpolate import CubicSpline
        d = float(np.max(np.abs(sp(t) - CubicSpline(x, y, bc_type="natural")(t))))
        R.leq("6 Natural spline", "Natural cubic spline", "max |S - scipy CubicSpline(natural)| on 801 pts", 1e-10, d, s, "tolerance")
    except ImportError:
        R.info("6 Natural spline", "Natural cubic spline", "scipy comparison", "skipped (scipy not installed)", s)

    # 7. validation -------------------------------------------------------------------
    s = "Dataset validation layer"
    rep = Dataset([0, 1, 1, 2], [0, 1, 2, 3]).validate()
    R.true("7 Validation", "Dataset", "duplicate abscissa rejected", "error reported", f"{len(rep.errors)} error(s)", any("duplicate" in e for e in rep.errors), s)
    rep = Dataset([0, 1, 1 + 1e-5, 2, 3], [0, 1, 1, 2, 3]).validate()
    R.true("7 Validation", "Dataset", "near-coincident nodes warned (not silently changed)", "warning reported", f"{len(rep.warnings)} warning(s)", any("nearly coincident" in w for w in rep.warnings), s)
    rep = Dataset([1.0], [2.0]).validate()
    R.true("7 Validation", "Dataset", "insufficient data (1 point) rejected", "error reported", f"{len(rep.errors)} error(s)", not rep.ok, s)
    rows, _, irep = import_csv("x,y\n0,1\n1,\n2,NaN\n3,4\n4,9\n")
    ds = Dataset.from_rows(rows)
    R.true("7 Validation", "CSV import", "missing values reported and rows dropped (no imputation)", "2 missing, 3 rows kept", f"{irep.n_missing} missing, {len(ds.x)} rows kept", irep.n_missing == 2 and len(ds.x) == 3, s)
    rows, _, _ = import_csv("x,y\n0,1\n1,inf\n2,5\n")
    ds = Dataset.from_rows(rows)
    R.true("7 Validation", "CSV import", "non-finite value rejected", "error reported", f"{len(ds.validate().errors)} error(s)", not ds.validate().ok, s)
    ds = Dataset([3, 1, 2], [9, 1, 4]); ds.sort()
    R.true("7 Validation", "Dataset", "unsorted input is sorted and the change logged", "x = [1,2,3] + log entry", f"x = {ds.x}, log: {ds.log[-1]}", ds.x == [1, 2, 3] and any("sorted" in m for m in ds.log), s)
    return R.rows


# ------------------------------------------------------------------------------------ studies
def _max_err(method, x, f_expr, t, degree=None, dtype=np.float64):
    f = compile_expression(f_expr)
    try:
        p = np.asarray(build(method, x, f(x), degree=degree, dtype=dtype)(t), dtype=np.float64)
    except Exception:
        return float("nan"), float("nan")
    e = f(t) - p
    ok = np.isfinite(e)
    return (float(np.max(np.abs(e[ok]))), float(np.sqrt(np.mean(e[ok] ** 2)))) if ok.any() else (float("nan"), float("nan"))


def study_node_count(func="runge", a=-1.0, b=1.0, ns=range(3, 31)):
    """Effect of node count n for uniform vs Chebyshev nodes (Runge phenomenon)."""
    t, rows = np.linspace(a, b, 2001), []
    for kind in ("uniform", "chebyshev"):
        for n in ns:
            x = make_nodes(kind, a, b, n)
            for m in ("Lagrange", "Piecewise linear", "Natural cubic spline"):
                mx, rm = _max_err(m, x, FUNCS[func], t)
                rows.append({"function": func, "nodes": kind, "n": n, "method": m, "series": f"{m} / {kind}",
                             "max_error": mx, "rmse": rm})
    return rows


def study_spacing(func="runge", a=-1.0, b=1.0, n=15):
    """Effect of node placement at fixed n."""
    t, rows = np.linspace(a, b, 2001), []
    for kind in ("uniform", "random", "clustered", "chebyshev"):
        x = make_nodes(kind, a, b, n, seed=3)
        for m in CORE_METHODS:
            mx, rm = _max_err(m, x, FUNCS[func], t)
            rows.append({"function": func, "n": n, "nodes": kind, "method": m, "max_error": mx, "rmse": rm})
    return rows


def study_degree(a=0.0, b=math.pi, n=16):
    """Local polynomial degree d on n fixed uniform nodes (d = n-1 is the global polynomial)."""
    rows = []
    for func, (lo, hi) in (("sin", (a, b)), ("runge", (-1.0, 1.0))):
        x, t = np.linspace(lo, hi, n), np.linspace(lo, hi, 2001)
        for d in range(1, n):
            mx, rm = _max_err("Lagrange", x, FUNCS[func], t, degree=d)
            rows.append({"function": func, "n": n, "degree": d, "series": f"f = {func}", "max_error": mx, "rmse": rm})
    return rows


def study_precision(ns=range(4, 41, 2)):
    """float32 vs float64 on Chebyshev nodes (well conditioned) and uniform nodes (ill conditioned)."""
    rows = []
    t = np.linspace(-1, 1, 1501)
    for kind in ("chebyshev", "uniform"):
        for n in ns:
            x = make_nodes(kind, -1.0, 1.0, n)
            for m in ("Lagrange", "Newton divided difference", "Natural cubic spline"):
                for dt in (np.float64, np.float32):
                    mx, _ = _max_err(m, x, "1/(1+25*x^2)" if kind == "chebyshev" else "sin(3*x)", t, dtype=dt)
                    rows.append({"nodes": kind, "n": n, "method": m, "precision": np.dtype(dt).name,
                                 "series": f"{m} {np.dtype(dt).name}", "max_error": mx})
    return rows


def study_noise(n=15, sigmas=(1e-3, 1e-2, 1e-1), trials=30, seed=1):
    """Noise sensitivity: amplification of data noise by each interpolant; regression for contrast."""
    x = np.linspace(-1, 1, n)
    f = compile_expression("sin(2*x)")
    y, t = f(x), np.linspace(-1, 1, 801)
    truth, rows = f(t), []
    for sg in sigmas:
        for m in CORE_METHODS:
            r = noise_sensitivity(m, x, y, t, sg, trials, seed, truth=truth)
            r["kind"] = "interpolation"
            rows.append(r)
        rng, rm = np.random.default_rng(seed), []
        for _ in range(trials):
            fit = polynomial_regression(x, y + rng.normal(0, sg, n), 5)
            rm.append(float(np.sqrt(np.mean((fit(t) - truth) ** 2))))
        rows.append({"method": "Least-squares polynomial (degree 5)", "sigma": sg, "trials": trials,
                     "mean amplification": float("nan"), "max amplification": float("nan"),
                     "mean RMSE vs truth": float(np.mean(rm)), "kind": "regression (approximation, not interpolation)"})
    return rows


def study_timing(ns=(5, 10, 20, 40, 80, 160, 320), m_queries=2000, repeats=5):
    rows = []
    t = np.linspace(-1, 1, m_queries)
    for n in ns:
        x = np.linspace(-1, 1, n)
        y = np.sin(3 * x)
        for m in CORE_METHODS:
            r = time_method(m, x, y, t, repeats=repeats)
            r["series"] = m
            rows.append(r)
    return rows


def application_holdout(every=3, csv_path=SENSOR_CSV):
    """Sensor application: hold out every `every`-th interior observation and predict it."""
    rows, _, _ = read_csv_file(csv_path)
    ds = Dataset.from_rows(rows)
    x, y = ds.arrays()
    idx = np.arange(1, len(x) - 1)
    held = idx[idx % every == 0]
    keep = np.setdiff1d(np.arange(len(x)), held)
    out = []
    for m in CORE_METHODS:
        it = build(m, x[keep], y[keep])
        r, rmax = node_residuals(it, x[keep], y[keep])
        met = reference_errors(x[held], y[held], it(x[held]))
        out.append({"method": m, "training nodes": len(keep), "held-out points": len(held),
                    "max node residual": rmax, "held-out max |e|": met["max |e|"],
                    "held-out MAE": met["MAE"], "held-out RMSE": met["RMSE"]})
    return out, (x, y, keep, held)
