"""Error metrics: node residuals (reproduction) versus reference errors (prediction)."""
from __future__ import annotations

import numpy as np


def node_residuals(interp, x_nodes, y_nodes):
    """r_i = y_i - P(x_i) at the nodes that were used to build the interpolant."""
    pred = np.asarray(interp(x_nodes), dtype=np.float64)
    r = np.asarray(y_nodes, dtype=np.float64) - pred
    return r, float(np.max(np.abs(r)))


def reference_errors(t, f_ref, pred, rel_floor=1e-3):
    """e_j = f(t_j) - P(t_j); max |e|, MAE = sum|e|/m, RMSE = sqrt(sum e^2/m).

    Relative error |e|/|f| is only reported where |f| >= rel_floor * max|f| ("sufficiently
    nonzero" references). Non-finite predictions (e.g. outside the range) are excluded and counted."""
    t, f, p = (np.asarray(v, dtype=np.float64) for v in (t, f_ref, pred))
    e = f - p
    ok = np.isfinite(e)
    m = int(ok.sum())
    out = {"points used (m)": m, "points excluded": int((~ok).sum())}
    if m == 0:
        out.update({"max |e|": np.nan, "MAE": np.nan, "RMSE": np.nan, "mean e (bias)": np.nan,
                    "max |e| at x": np.nan, "max relative error": np.nan, "points for relative error": 0})
        return out
    ea = np.abs(e[ok])
    out["max |e|"] = float(ea.max())
    out["max |e| at x"] = float(t[ok][ea.argmax()])
    out["MAE"] = float(ea.sum() / m)
    out["RMSE"] = float(np.sqrt((e[ok] ** 2).sum() / m))
    out["mean e (bias)"] = float(e[ok].mean())
    fa = np.abs(f[ok])
    big = fa >= rel_floor * fa.max() if fa.max() > 0 else np.zeros_like(fa, dtype=bool)
    out["points for relative error"] = int(big.sum())
    out["max relative error"] = float((ea[big] / fa[big]).max()) if big.any() else float("nan")
    return out
