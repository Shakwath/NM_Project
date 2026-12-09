#!/usr/bin/env python3
"""Reproducible experiment runner.

Runs the 7 specification test cases and the parameter studies (node count, spacing, degree,
precision, noise, timing) plus the sensor application, and writes CSV tables, PNG plots and a
Markdown validation report into ./outputs. All random choices use fixed seeds."""
import argparse
import os
import platform
import sys

import numpy as np

from interpolab.algorithms import CORE_METHODS, build
from interpolab.analysis import experiments as ex
from interpolab.cases import CASES
from interpolab.data import compile_expression
from interpolab.viz import export, plots


def write(path, text):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def save_fig(fig, path):
    with open(path, "wb") as fh:
        fh.write(export.figure_bytes(fig))


def md_table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r[c]).replace("|", "/") for c in cols) + " |")
    return "\n".join(out)


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    P = lambda name: os.path.join(outdir, name)

    # 1. specification test cases ---------------------------------------------------------
    rows = ex.run_validation_cases()
    write(P("validation_cases.csv"), export.rows_to_csv(rows))
    n_pass = sum(r["result"] == "PASS" for r in rows)
    n_fail = sum(r["result"] == "FAIL" for r in rows)
    report = ["# Validation report", "",
              f"Python {sys.version.split()[0]}, NumPy {np.__version__}, {platform.platform()}", "",
              f"**{n_pass} checks passed, {n_fail} failed, {len(rows) - n_pass - n_fail} informational.**", "",
              md_table(rows, ["case", "method", "test", "expected", "actual", "tolerance", "result", "settings"])]

    # 2. studies --------------------------------------------------------------------------
    rn = ex.study_node_count("runge")
    write(P("study_node_count.csv"), export.rows_to_csv(rn))
    save_fig(plots.plot_series(rn, "n", "max_error", "series", logy=True,
                               title="Runge function: max error vs number of nodes (uniform vs Chebyshev)"),
             P("study_node_count.png"))

    sp = ex.study_spacing("runge")
    write(P("study_spacing.csv"), export.rows_to_csv(sp))
    degs = ex.study_degree()
    write(P("study_degree.csv"), export.rows_to_csv(degs))
    save_fig(plots.plot_series(degs, "degree", "max_error", "series", logy=True,
                               title="Local polynomial degree on 16 uniform nodes (degree 15 = global)"),
             P("study_degree.png"))

    pr = ex.study_precision()
    write(P("study_precision.csv"), export.rows_to_csv(pr))
    for kind in ("chebyshev", "uniform"):
        save_fig(plots.plot_series([r for r in pr if r["nodes"] == kind], "n", "max_error", "series", logy=True,
                                   title=f"float32 vs float64, {kind} nodes"), P(f"study_precision_{kind}.png"))

    nz = ex.study_noise()
    write(P("study_noise.csv"), export.rows_to_csv(nz, ["kind", "method", "sigma", "trials", "mean amplification",
                                                        "max amplification", "mean RMSE vs truth"]))
    tm = ex.study_timing()
    write(P("study_timing.csv"), export.rows_to_csv(tm))
    save_fig(plots.plot_series(tm, "n_nodes", "construct_ms", "series", logy=True, logx=True,
                               title="Construction time (ms), median of 5", xlabel="number of nodes n"),
             P("study_timing_construct.png"))
    save_fig(plots.plot_series(tm, "n_nodes", "evaluate_ms", "series", logy=True, logx=True,
                               title="Evaluation time (ms) for 2000 queries, median of 5", xlabel="number of nodes n"),
             P("study_timing_evaluate.png"))

    # Runge demo figure with the specification's irregular nodes
    c = CASES["runge"]
    f = compile_expression(c["expr"])
    x = np.array(c["nodes"], float)
    t = np.linspace(-1, 1, 801)
    curves = {m: (t, build(m, x, f(x))(t)) for m in CORE_METHODS}
    save_fig(plots.plot_interpolants(x, f(x), curves, reference=(t, f(t)), ylim=(-1.5, 2.0),
                                     title="Runge function on irregular nodes: global polynomial oscillates"),
             P("runge_demo.png"))

    # 3. application ------------------------------------------------------------------------
    app, (ax, ay, keep, held) = ex.application_holdout(every=3)
    write(P("application_holdout.csv"), export.rows_to_csv(app))
    tt = np.linspace(ax[0], ax[-1], 400)
    curves = {m: (tt, build(m, ax[keep], ay[keep])(tt)) for m in CORE_METHODS}
    fig = plots.plot_interpolants(ax[keep], ay[keep], curves, unused=(ax[held], ay[held]),
                                  title="Sensor application: held-out observations (hollow) vs predictions",
                                  xlabel="hour of day", ylabel="temperature (deg C)")
    save_fig(fig, P("application_holdout.png"))

    report += ["", "## Study summaries", "",
               "### Spacing (Runge function, n = 15)", md_table(
                   [{**r, "max_error": f"{r['max_error']:.3e}", "rmse": f"{r['rmse']:.3e}"} for r in sp],
                   ["nodes", "method", "max_error", "rmse"]), "",
               "### Noise sensitivity (n = 15 uniform nodes, f = sin 2x)", md_table(
                   [{k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()} for r in nz],
                   ["kind", "method", "sigma", "mean amplification", "max amplification", "mean RMSE vs truth"]), "",
               "### Application: sensor hold-out", md_table(
                   [{k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()} for r in app],
                   list(app[0].keys())), "",
               "Timing results are machine dependent; see study_timing.csv.", ""]
    write(P("validation_report.md"), "\n".join(report))

    print(f"validation cases: {n_pass} passed, {n_fail} failed, {len(rows) - n_pass - n_fail} informational")
    print(f"outputs written to {os.path.abspath(outdir)}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="outputs", help="output directory (default: outputs)")
    sys.exit(main(ap.parse_args().out))
